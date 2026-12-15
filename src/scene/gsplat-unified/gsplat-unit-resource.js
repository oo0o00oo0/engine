import { GSplatSogData } from '../gsplat/gsplat-sog-data.js';
import { GSplatSogResource } from '../gsplat/gsplat-sog-resource.js';
import {
    GSPLAT_FORM_FULL, GSPLAT_FORM_NO_SH, GSPLAT_FORM_POINTS, GSPLAT_FORM_POINTS_COLOR
} from './constants.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { Texture } from '../../platform/graphics/texture.js'
 */

/**
 * Infers the rendered {@link GSPLAT_FORM_POINTS|GSPLAT_FORM_*} level supported by a unit's
 * available component textures.
 *
 * @param {object} parts - Component textures for a unit.
 * @returns {number} One of GSPLAT_FORM_POINTS..GSPLAT_FORM_FULL.
 */
const inferUnitPartsForm = (parts) => {
    if (parts.sh0 && parts.quats && parts.scales && parts.sh_labels && parts.sh_centroids) {
        return GSPLAT_FORM_FULL;
    }
    if (parts.sh0 && parts.quats && parts.scales) {
        return GSPLAT_FORM_NO_SH;
    }
    if (parts.sh0) {
        return GSPLAT_FORM_POINTS_COLOR;
    }
    return GSPLAT_FORM_POINTS;
};

/**
 * Whether two 256-entry codebooks hold the same values. The units of a store share their table
 * set's arrays, so the comparison is usually by reference.
 *
 * @param {ArrayLike<number>|null|undefined} a - A codebook.
 * @param {ArrayLike<number>|null|undefined} b - Another codebook.
 * @returns {boolean} True if they are equal.
 */
const sameCodebook = (a, b) => {
    if (a === b) return true;
    if (!a || !b || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) return false;
    }
    return true;
};

/**
 * Ref-counted GPU texture pool for plan-driven chunk-store units and shared palettes. Allows
 * in-place form upgrades to share already-uploaded unit textures (`means_l`, `means_u`, `sh0`,
 * `quats`, `scales`) and store-wide shared palettes (`sh_centroids`) across immutable
 * {@link GSplatSogResource} snapshots, destroying each texture only when its final holder
 * releases it (including deferred {@link GSplatResourceCleanup}). Units with the same codebooks
 * share one codebook texture, held like the others only by the units using it.
 */
class GSplatTexturePool {
    /**
     * @type {Map<Texture, number>}
     * @private
     */
    _refs = new Map();

    /**
     * @type {WeakSet<Texture>}
     * @private
     */
    _releasedSources = new WeakSet();

    /**
     * The live shared codebook textures, by texture.
     *
     * @type {Map<Texture, { device: GraphicsDevice, scales: ArrayLike<number>|undefined, sh0: ArrayLike<number>|undefined, shN: ArrayLike<number>|undefined }>}
     * @private
     */
    _codebooks = new Map();

    /**
     * Increments the reference count of a texture.
     *
     * @param {Texture|null|undefined} texture - The texture to retain.
     * @returns {Texture|null} The retained texture, or null.
     */
    retain(texture) {
        if (!texture) return null;
        this._refs.set(texture, (this._refs.get(texture) ?? 0) + 1);
        return texture;
    }

    /**
     * Decrements the reference count of a texture, destroying it when it reaches zero.
     *
     * @param {Texture|null|undefined} texture - The texture to release.
     */
    release(texture) {
        if (!texture) return;
        const next = (this._refs.get(texture) ?? 0) - 1;
        if (next > 0) {
            this._refs.set(texture, next);
        } else {
            this._refs.delete(texture);
            this._codebooks.delete(texture);
            texture.destroy?.();
        }
    }

    /**
     * Returns the codebook texture for a unit's SOG v2+ meta, shared by every unit with the same
     * codebooks. Not retained: the units using it retain it through their handles.
     *
     * @param {GraphicsDevice} device - The graphics device.
     * @param {object} meta - Unit SOG v2+ meta.
     * @returns {Texture} The shared codebook texture.
     */
    getOrCreateCodebookTexture(device, meta) {
        GSplatSogData.patchCodebooks(meta);
        const scales = meta.scales?.codebook;
        const sh0 = meta.sh0?.codebook;
        const shN = meta.shN?.codebook;
        for (const [texture, cb] of this._codebooks) {
            if (cb.device === device && sameCodebook(cb.scales, scales) && sameCodebook(cb.sh0, sh0) && sameCodebook(cb.shN, shN)) {
                return texture;
            }
        }
        const texture = GSplatSogData.createCodebookTexture(device, meta, 'sogCodebook_shared');
        this._codebooks.set(texture, { device, scales, sh0, shN });
        return texture;
    }

    /**
     * Retains a set of textures and returns an idempotent {@link GSplatTextureHandle} suitable
     * for {@link GSplatSogData#textureHandle}.
     *
     * @param {Array<Texture|null|undefined>} textures - Textures used by a unit resource.
     * @returns {{ release: () => void, releaseSource: () => void }} Texture handle.
     */
    createHandle(textures) {
        const held = [];
        for (let i = 0; i < textures.length; i++) {
            const t = textures[i];
            if (t) {
                this.retain(t);
                held.push(t);
            }
        }
        let released = false;
        return {
            release: () => {
                if (released) return;
                released = true;
                for (let i = 0; i < held.length; i++) {
                    this.release(held[i]);
                }
                held.length = 0;
            },
            releaseSource: () => {
                for (let i = 0; i < held.length; i++) {
                    const t = held[i];

                    // a shared codebook outlives the unit releasing it, so it keeps its 4 KB source
                    if (!this._releasedSources.has(t) && !this._codebooks.has(t)) {
                        this._releasedSources.add(t);
                        t.setReleaseSourceAfterUpload?.();
                    }
                }
            }
        };
    }

    /**
     * Returns the current reference count of a tracked texture (0 if untracked).
     *
     * @param {Texture} texture - Texture to query.
     * @returns {number} Active ref count.
     */
    getRefCount(texture) {
        return this._refs.get(texture) ?? 0;
    }

    /**
     * Destroys all textures still tracked by this pool.
     */
    destroy() {
        for (const texture of this._refs.keys()) {
            texture.destroy?.();
        }
        this._refs.clear();
        this._codebooks.clear();
    }
}

/**
 * Builds a {@link GSplatSogData} from unit metadata and decoded component textures.
 *
 * @param {object} meta - Unit SOG v2 meta from `readChunkStore(...).unitMeta(u)`.
 * @param {object} parts - Component textures (`means_l`, `means_u`, optional `sh0`, `quats`,
 * `scales`, `sh_labels`, `sh_centroids`).
 * @param {object} [options] - Optional `url`, `texturePool`, `form`.
 * @returns {{ data: GSplatSogData, form: number }} Prepared data and form.
 */
const buildUnitSogData = (meta, parts, options = {}) => {
    if (!parts?.means_l || !parts?.means_u) {
        throw new Error('chunk-store unit requires means_l and means_u textures');
    }
    const data = new GSplatSogData();
    data.url = options.url ?? '';
    data.meta = meta;
    data.numSplats = meta.count;
    data.means_l = parts.means_l;
    data.means_u = parts.means_u;
    data.sh0 = parts.sh0 ?? null;
    data.quats = parts.quats ?? null;
    data.scales = parts.scales ?? null;
    const hasSH = !!(parts.sh_labels && parts.sh_centroids);
    data.sh_labels = hasSH ? parts.sh_labels : null;
    data.sh_centroids = hasSH ? parts.sh_centroids : null;
    data.shBands = hasSH ? GSplatSogData.calcBands(data.sh_centroids.width) : 0;
    const pool = options.texturePool;
    if (pool) {
        const device = data.means_l.device;
        if (meta.version >= 2 && device && !device._destroyed) {
            data.codebookTexture = pool.getOrCreateCodebookTexture(device, meta);
            data._ownsCodebookTexture = false;
        }
        data.textureHandle = pool.createHandle([
            data.means_l,
            data.means_u,
            data.sh0,
            data.quats,
            data.scales,
            data.sh_labels,
            data.sh_centroids,
            data.codebookTexture
        ]);
    }
    data.prepareCodebook();
    return { data, form: options.form ?? inferUnitPartsForm(parts) };
};

/**
 * Synchronously constructs a {@link GSplatSogResource} from decoded chunk-store unit textures,
 * reusing existing `centers` when supplied (zero GPU readback on form upgrades).
 *
 * @param {GraphicsDevice} device - The graphics device.
 * @param {object} meta - Unit SOG v2 meta.
 * @param {object} parts - Decoded component textures.
 * @param {object} [options] - Optional `url`, `texturePool`, `centers`, `form`.
 * @returns {{ resource: GSplatSogResource, form: number }} Resource and form level.
 */
const createChunkStoreUnitResource = (device, meta, parts, options = {}) => {
    const { data, form } = buildUnitSogData(meta, parts, options);
    const resource = new GSplatSogResource(device, data, { prepareCenters: false });
    if (options.centers) {
        resource.centers = options.centers;
    }
    return { resource, form };
};

/**
 * Asynchronously prepares a {@link GSplatSogResource} from decoded chunk-store unit textures,
 * generating CPU centers only when `options.centers` is not provided and `prepareCenters !== false`.
 *
 * @param {GraphicsDevice} device - The graphics device.
 * @param {object} meta - Unit SOG v2 meta.
 * @param {object} parts - Decoded component textures.
 * @param {object} [options] - Optional `url`, `texturePool`, `centers`, `prepareCenters`, `form`.
 * @returns {Promise<{ resource: GSplatSogResource, form: number }>} Prepared resource and form.
 */
const prepareChunkStoreUnitResource = async (device, meta, parts, options = {}) => {
    if (options.centers || options.prepareCenters === false) {
        return createChunkStoreUnitResource(device, meta, parts, options);
    }
    const { data, form } = buildUnitSogData(meta, parts, options);
    try {
        await data.prepareGpuData();
        if (data.destroyed || device._destroyed) {
            data.destroy();
            throw new Error('chunk-store unit preparation aborted');
        }
        const resource = new GSplatSogResource(device, data, { prepareCenters: true });
        return { resource, form };
    } catch (err) {
        data.destroy();
        throw err;
    }
};

export {
    GSplatTexturePool,
    createChunkStoreUnitResource,
    inferUnitPartsForm,
    prepareChunkStoreUnitResource
};
