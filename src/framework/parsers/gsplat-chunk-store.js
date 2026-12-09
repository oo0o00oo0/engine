import { path } from '../../core/path.js';
import { http, Http } from '../../platform/net/http.js';
import { GSplatOctreeResource } from '../../scene/gsplat-unified/gsplat-octree.resource.js';
import {
    GSplatTexturePool,
    createChunkStoreUnitResource,
    inferUnitPartsForm,
    prepareChunkStoreUnitResource
} from '../../scene/gsplat-unified/gsplat-unit-resource.js';
import { GSplatAssetLoader } from '../components/gsplat/gsplat-asset-loader.js';

/**
 * @import { AppBase } from '../app-base.js'
 * @import { ResourceHandlerCallback } from '../handlers/handler.js'
 */

const WFCN_MAGIC = 0x4e434657; // 'WFCN' little-endian
const TABLE_SET_BYTES = 3 * 256 * 4 + 8;
const COMPONENT_FILES = ['means_l.webp', 'means_u.webp', 'sh0.webp', 'quats.webp', 'scales.webp', 'shN_labels.webp'];

/**
 * Returns a DataView over an ArrayBuffer or ArrayBufferView.
 *
 * @param {ArrayBuffer|ArrayBufferView} input - Binary buffer.
 * @returns {DataView} View over the input bytes.
 */
const toDataView = (input) => {
    if (ArrayBuffer.isView(input)) {
        return new DataView(input.buffer, input.byteOffset, input.byteLength);
    }
    if (input instanceof ArrayBuffer) {
        return new DataView(input);
    }
    throw new Error('chunk-store: expected ArrayBuffer or ArrayBufferView');
};

/**
 * Reads a chunk-native store's binary index (`index.bin`, `WFCN` v1 component-major or v2
 * unit-blob, `components = 6 | 7`) and `tables.bin` into flat octree node arrays, unit metadata,
 * and per-unit SOG v2 meta builders.
 *
 * Each group is a chain of `levels` nodes with its coarsest level on top, so node
 * `(levels - 1 - level) * groups + group` holds that level of that group, breadth first.
 *
 * @param {ArrayBuffer|ArrayBufferView} index - The bytes of `index.bin`.
 * @param {ArrayBuffer|ArrayBufferView} tables - The bytes of `tables.bin`.
 * @returns {{ data: object, store: object, unitMeta: (unit: number) => object }} Parsed store.
 */
const readChunkStore = (index, tables) => {
    const v = toDataView(index);
    if (v.byteLength < 24 || v.getUint32(0, true) !== WFCN_MAGIC) {
        throw new Error('not a chunk-native index');
    }
    const version = v.getUint32(4, true);
    if (version !== 1 && version !== 2) {
        throw new Error(`unsupported chunk-native index version: ${version}`);
    }
    const levels = v.getUint32(8, true);
    const groups = v.getUint32(12, true);
    const units = v.getUint32(16, true);
    const components = v.getUint32(20, true);
    if (levels < 1) {
        throw new Error('chunk-native index must have at least 1 level');
    }
    if (components < 6) {
        throw new Error(`chunk-native index requires at least 6 components, got ${components}`);
    }

    const groupBytes = 32 + 12 * levels;
    const unitBase = 24 + groups * groupBytes;
    const unitBytes = 36 + 4 * components;
    if (v.byteLength !== unitBase + units * unitBytes) {
        throw new Error('chunk-native index size mismatch');
    }

    const tv = toDataView(tables);
    if (tv.byteLength < 4) {
        throw new Error('chunk-native tables truncated');
    }
    const setCount = tv.getUint32(0, true);
    if (tv.byteLength !== 4 + setCount * TABLE_SET_BYTES) {
        throw new Error('chunk-native tables size mismatch');
    }
    const tableSets = [];
    for (let s = 0, at = 4; s < setCount; s++, at += TABLE_SET_BYTES) {
        const readCodebook = (offset) => {
            const arr = new Array(256);
            for (let i = 0; i < 256; i++) {
                arr[i] = tv.getFloat32(offset + i * 4, true);
            }
            return arr;
        };
        tableSets.push({
            scales: readCodebook(at),
            sh0: readCodebook(at + 1024),
            shN: readCodebook(at + 2048),
            entries: tv.getUint32(at + 3072, true),
            paletteBytes: tv.getUint32(at + 3076, true)
        });
    }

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
    const min = groups > 0 ? [Infinity, Infinity, Infinity] : [0, 0, 0];
    const max = groups > 0 ? [-Infinity, -Infinity, -Infinity] : [0, 0, 0];

    for (let g = 0; g < groups; g++) {
        const at = 24 + g * groupBytes;
        id[g] = v.getUint32(at, true);
        chunk[g] = v.getInt32(at + 4, true);
        const bx0 = v.getFloat32(at + 8, true);
        const by0 = v.getFloat32(at + 12, true);
        const bz0 = v.getFloat32(at + 16, true);
        const bx1 = v.getFloat32(at + 20, true);
        const by1 = v.getFloat32(at + 24, true);
        const bz1 = v.getFloat32(at + 28, true);
        if (bx0 < min[0]) min[0] = bx0;
        if (by0 < min[1]) min[1] = by0;
        if (bz0 < min[2]) min[2] = bz0;
        if (bx1 > max[0]) max[0] = bx1;
        if (by1 > max[1]) max[1] = by1;
        if (bz1 > max[2]) max[2] = bz1;

        for (let l = 0; l < levels; l++) {
            const n = (levels - 1 - l) * groups + g;
            const place = at + 32 + l * 12;
            parent[n] = l === levels - 1 ? -1 : n - groups;
            childStart[n] = l > 0 ? n + groups : count;
            childCount[n] = l > 0 ? 1 : 0;
            level[n] = l;
            const rowCount = v.getUint32(place + 8, true);
            splats[n] = rowCount;
            file[n] = rowCount > 0 ? v.getUint32(place, true) : -1;
            offset[n] = v.getUint32(place + 4, true);
            const b = n * 6;
            bounds[b] = bx0;
            bounds[b + 1] = by0;
            bounds[b + 2] = bz0;
            bounds[b + 3] = bx1;
            bounds[b + 4] = by1;
            bounds[b + 5] = bz1;
        }
    }

    const unitLevel = new Uint32Array(units);
    const unitTableSet = new Uint32Array(units);
    const unitRows = new Uint32Array(units);
    const unitMeans = new Float32Array(units * 6);
    const unitLengths = new Uint32Array(units * components);
    for (let u = 0; u < units; u++) {
        const at = unitBase + u * unitBytes;
        unitLevel[u] = v.getUint32(at, true);
        const tSet = v.getUint32(at + 4, true);
        if (tSet >= setCount) {
            throw new Error(`chunk-native unit ${u} references missing table set ${tSet}`);
        }
        unitTableSet[u] = tSet;
        unitRows[u] = v.getUint32(at + 8, true);
        const mb = u * 6;
        for (let k = 0; k < 6; k++) {
            unitMeans[mb + k] = v.getFloat32(at + 12 + k * 4, true);
        }
        const lb = u * components;
        for (let c = 0; c < components; c++) {
            unitLengths[lb + c] = v.getUint32(at + 36 + c * 4, true);
        }
    }

    const unitMeta = (u) => {
        if (u < 0 || u >= units) {
            throw new RangeError(`chunk-native unit index out of range: ${u}`);
        }
        const set = unitTableSet[u];
        const s = tableSets[set];
        const mb = u * 6;
        return {
            version: 2,
            count: unitRows[u],
            means: {
                mins: [unitMeans[mb], unitMeans[mb + 1], unitMeans[mb + 2]],
                maxs: [unitMeans[mb + 3], unitMeans[mb + 4], unitMeans[mb + 5]],
                files: COMPONENT_FILES.slice(0, 2)
            },
            sh0: { codebook: s.sh0, files: [COMPONENT_FILES[2]] },
            quats: { files: [COMPONENT_FILES[3]] },
            scales: { codebook: s.scales, files: [COMPONENT_FILES[4]] },
            shN: {
                count: s.entries,
                bands: 3,
                codebook: s.shN,
                files: [`../../palette/${set}.webp`, COMPONENT_FILES[5]]
            }
        };
    };

    const store = {
        version,
        levels,
        groups,
        units,
        components,
        groupId: id,
        groupChunk: chunk,
        unitLevel,
        unitTableSet,
        unitRows,
        unitMeans,
        unitLengths,
        tableSets
    };

    return {
        data: {
            lodLevels: levels,
            filenames: Array.from({ length: units }, (_, u) => `u/${u}/meta.json`),
            nodes: { parent, childStart, childCount, level, file, offset, splats, bounds },
            bound: { min, max },
            groups: { id, chunk },
            store
        },
        store,
        unitMeta
    };
};

/**
 * Parser for a chunk-native Gaussian splat store, loaded by the URL of its `index.bin`. When
 * `asset.options?.planDriven` is true, creates a pure-consumer {@link GSplatOctreeResource} with
 * no per-octree {@link GSplatAssetLoader} URL queue; otherwise attaches a standard loader whose
 * `describe` hook synthesizes each unit's SOG meta from `index.bin` and `tables.bin`.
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
        return context.basename === 'index.bin' || context.basename === 'store.json';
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
        const cleanLoad = url.load.split('?')[0];
        const dir = path.getDirectory(cleanLoad);
        const indexUrl = path.getBasename(cleanLoad) === 'store.json' ? path.join(dir, 'index.bin') : url.load;
        const tablesUrl = path.join(dir, 'tables.bin');
        Promise.all([get(indexUrl), get(tablesUrl)]).then(([index, tables]) => {
            const store = readChunkStore(index, tables);
            let assetLoader = null;
            if (!asset?.options?.planDriven) {
                assetLoader = new GSplatAssetLoader(this.app.assets);
            }
            const resource = new GSplatOctreeResource(asset.file.url, store.data, assetLoader);
            if (assetLoader) {
                const files = resource.octree.files;
                const unitOf = new Map(files.map((f, u) => [f.url, u]));
                assetLoader.describe = (fileUrl) => {
                    const u = unitOf.get(fileUrl);
                    return u === undefined ? undefined : { data: store.unitMeta(u) };
                };
            }
            callback(null, resource);
        }).catch((err) => {
            callback(`Error loading chunk-native store: ${url.original} [${err}]`);
        });
    }
}

export {
    GSplatChunkStoreParser,
    GSplatTexturePool,
    createChunkStoreUnitResource,
    inferUnitPartsForm,
    prepareChunkStoreUnitResource,
    readChunkStore
};
