import { path } from '../../core/path.js';
import { http, Http } from '../../platform/net/http.js';
import { GSplatOctreeResource } from '../../scene/gsplat-unified/gsplat-octree.resource.js';
import { GSplatAssetLoader } from '../components/gsplat/gsplat-asset-loader.js';

/**
 * @import { AppBase } from '../app-base.js'
 * @import { ResourceHandlerCallback } from '../handlers/handler.js'
 */

const COMPONENT_FILES = ['means_l.webp', 'means_u.webp', 'sh0.webp', 'quats.webp', 'scales.webp', 'shN_labels.webp'];

/**
 * Reads a chunk-native store's binary index and tables into the octree's flat nodes and each
 * unit's SOG meta. The index (`index.bin`, little-endian) is a 24 byte header (`WFCN`, version,
 * levels, groups, units, components), then per group its id, chunk, level-0 bounds and per level
 * its unit, first row and row count, then per unit its level, table set, rows, means range and
 * component byte lengths. Each group is a chain of nodes, its coarsest level on top, so node
 * `(levels - 1 - level) * groups + group` holds that level of that group, breadth first. The
 * tables (`tables.bin`) hold per table set the scales, base colour and harmonics codebooks and the
 * palette's size; table set `t`'s palette is `palette/<t>.webp`.
 *
 * @param {ArrayBuffer} index - The bytes of `index.bin`.
 * @param {ArrayBuffer} tables - The bytes of `tables.bin`.
 * @returns {{ data: object, unitMeta: (unit: number) => object }} The octree data, and the SOG
 * meta of unit `unit` (the file `u/<unit>/meta.json`, which is never fetched). The data's
 * `groups` hold each group's id and chunk (-1 for a rest cell), in the order of the top nodes.
 * @ignore
 */
const readChunkStore = (index, tables) => {
    const v = new DataView(index);
    if (v.getUint32(0, true) !== 0x4e434657) throw new Error('not a chunk-native index');
    const [levels, groups, units, components] = [8, 12, 16, 20].map(o => v.getUint32(o, true));
    const groupBytes = 32 + 12 * levels;
    const unitBase = 24 + groups * groupBytes;
    if (index.byteLength !== unitBase + units * (36 + 4 * components)) throw new Error('chunk-native index size');

    const count = levels * groups;
    const id = new Uint32Array(groups);
    const chunk = new Int32Array(groups);
    const parent = new Int32Array(count);
    const childStart = new Int32Array(count);
    const childCount = new Int32Array(count);
    const level = new Int16Array(count);
    const file = new Int32Array(count);
    const offset = new Uint32Array(count);
    const splats = new Float64Array(count);
    const bounds = new Float32Array(count * 6);
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let g = 0; g < groups; g++) {
        const at = 24 + g * groupBytes;
        id[g] = v.getUint32(at, true);
        chunk[g] = v.getInt32(at + 4, true);
        const box = new Float32Array(index, at + 8, 6);
        for (let k = 0; k < 3; k++) {
            min[k] = Math.min(min[k], box[k]);
            max[k] = Math.max(max[k], box[k + 3]);
        }
        for (let l = 0; l < levels; l++) {
            const n = (levels - 1 - l) * groups + g;
            const place = at + 32 + l * 12;
            parent[n] = l === levels - 1 ? -1 : n - groups;
            childStart[n] = l > 0 ? n + groups : count;
            childCount[n] = l > 0 ? 1 : 0;
            level[n] = l;
            splats[n] = v.getUint32(place + 8, true);
            file[n] = splats[n] > 0 ? v.getUint32(place, true) : -1;
            offset[n] = v.getUint32(place + 4, true);
            bounds.set(box, n * 6);
        }
    }

    const t = new DataView(tables);
    const sets = [];
    for (let s = 0, at = 4; s < t.getUint32(0, true); s++, at += 3 * 1024 + 8) {
        const codebook = k => Array.from(new Float32Array(tables.slice(at + k * 1024, at + (k + 1) * 1024)));
        sets.push({ scales: codebook(0), sh0: codebook(1), shN: codebook(2), entries: t.getUint32(at + 3 * 1024, true) });
    }

    const unitMeta = (u) => {
        const at = unitBase + u * (36 + 4 * components);
        const set = v.getUint32(at + 4, true);
        const range = Array.from(new Float32Array(index.slice(at + 12, at + 36)));
        const s = sets[set];
        return {
            version: 2,
            count: v.getUint32(at + 8, true),
            means: { mins: range.slice(0, 3), maxs: range.slice(3, 6), files: COMPONENT_FILES.slice(0, 2) },
            sh0: { codebook: s.sh0, files: [COMPONENT_FILES[2]] },
            quats: { files: [COMPONENT_FILES[3]] },
            scales: { codebook: s.scales, files: [COMPONENT_FILES[4]] },
            shN: { count: s.entries, bands: 3, codebook: s.shN, files: [`../../palette/${set}.webp`, COMPONENT_FILES[5]] }
        };
    };

    return {
        data: {
            lodLevels: levels,
            filenames: Array.from({ length: units }, (_, u) => `u/${u}/meta.json`),
            nodes: { parent, childStart, childCount, level, file, offset, splats, bounds },
            bound: { min, max },
            // not read by the octree: the id and chunk of each group (top node g), for the application
            groups: { id, chunk }
        },
        unitMeta
    };
};

/**
 * Parser for a chunk-native Gaussian splat store, loaded by the URL of its `index.bin`: the
 * octree's nodes come from the binary index and each unit's SOG meta from the index and
 * `tables.bin` beside it, so no JSON manifest and no per-file meta is fetched.
 *
 * @ignore
 */
class GSplatChunkStoreParser {
    /** @type {AppBase} */
    app;

    /**
     * @param {AppBase} app - The app instance.
     */
    constructor(app) {
        this.app = app;
    }

    canParse(context) {
        return context.basename === 'index.bin';
    }

    /**
     * @param {object} url - The URL of the resource to load.
     * @param {string} url.load - The URL to use for loading the resource.
     * @param {string} url.original - The original URL useful for identifying the resource type.
     * @param {ResourceHandlerCallback} callback - The callback used when
     * the resource is loaded or an error occurs.
     * @param {object} asset - Container asset.
     */
    load(url, callback, asset) {
        if (typeof url === 'string') {
            url = { load: url, original: url };
        }
        const options = {
            retry: this.handler.maxRetries > 0,
            maxRetries: this.handler.maxRetries,
            responseType: Http.ResponseType.ARRAY_BUFFER
        };
        const get = target => new Promise((resolve, reject) => {
            http.get(target, options, (err, data) => (err ? reject(err) : resolve(data)));
        });
        const tablesUrl = path.join(path.getDirectory(url.load), 'tables.bin');
        Promise.all([get(url.load), get(tablesUrl)]).then(([index, tables]) => {
            const store = readChunkStore(index, tables);
            const assetLoader = new GSplatAssetLoader(this.app.assets);
            const resource = new GSplatOctreeResource(asset.file.url, store.data, assetLoader);
            const files = resource.octree.files;
            const unitOf = new Map(files.map((f, u) => [f.url, u]));
            assetLoader.describe = (fileUrl) => {
                const u = unitOf.get(fileUrl);
                return u === undefined ? undefined : { data: store.unitMeta(u) };
            };
            callback(null, resource);
        }).catch((err) => {
            callback(`Error loading chunk-native store: ${url.original} [${err}]`);
        });
    }
}

export { GSplatChunkStoreParser, readChunkStore };
