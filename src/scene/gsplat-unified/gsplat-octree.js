import { buildLodTree } from './gsplat-lod-tree.js';
import { path } from '../../core/path.js';
import { Debug } from '../../core/debug.js';
import { Tracing } from '../../core/tracing.js';
import { TRACEID_OCTREE_RESOURCES } from '../../core/constants.js';
import { GSPLAT_FORM_FULL } from './constants.js';
import { GSplatTexturePool, createChunkStoreUnitResource } from './gsplat-unit-resource.js';
// Temporary array reused to avoid allocations during cooldown ticking
const _toDelete = [];

// Temporaries reused to order file requests by priority
const _requestOrder = [];
const _requestPriority = new Map();


/**
 * @import { GSplatResource } from '../gsplat/gsplat-resource.js'
 * @import { GSplatAssetLoaderBase } from './gsplat-asset-loader-base.js'
 */

/**
 * The level of detail tree of a streamed GSplat. Every node holds a single LOD level of its region,
 * as a range of splats in one of the octree's files, and is replaced by its children when more
 * detail is needed - the children together cover the same region at the next finer level. A
 * manifest holding its data in the leaves of its octree only, each leaf with every LOD level of its
 * region, is reorganized into such a tree on creation, see buildLodTree.
 *
 * @ignore
 */
class GSplatOctree {
    /**
     * The number of nodes.
     *
     * @type {number}
     */
    nodeCount;

    /**
     * Per node, the file holding its level's splats, -1 for none.
     *
     * @type {Int32Array}
     */
    nodeFile;

    /**
     * Per node, the offset of its level's splats in that file; their count is
     * {@link GSplatOctree#nodeSplats}.
     *
     * @type {Uint32Array}
     */
    nodeOffset;

    /**
     * Packed per-node axis-aligned bounds in octree local space for CPU hot paths (e.g. LOD).
     * Length is {@link GSplatOctree#nodeCount} * 6. For node index `i`, base `b = i * 6`:
     * `[minX, minY, minZ, maxX, maxY, maxZ]`.
     *
     * @type {Float32Array}
     */
    nodeBoundsMinMax;

    /**
     * Per file, the union of its nodes' bounds, packed as {@link GSplatOctree#nodeBoundsMinMax}
     * (zero for a file no node references). Culls a drawn interval merged from several nodes.
     *
     * @type {Float32Array}
     */
    fileBoundsMinMax;

    /**
     * Number of semantic groups in a chunk-native store (0 for legacy tree manifests).
     *
     * @type {number}
     */
    groupCount = 0;

    /**
     * Optional chunk-native group metadata (`{ id: Uint32Array, chunk: Int32Array }`).
     *
     * @type {{ id: Uint32Array, chunk: Int32Array }|null}
     */
    groups = null;

    /**
     * Index of each node's parent node, -1 for the top level nodes. Nodes are stored breadth first,
     * so a parent always precedes its children and the children of a node are contiguous.
     *
     * @type {Int32Array}
     */
    parentIndex;

    /**
     * Index of each node's first child, valid when {@link GSplatOctree#childCount} is not zero.
     *
     * @type {Int32Array}
     */
    childStart;

    /**
     * Number of children of each node, zero for the leaves.
     *
     * @type {Int32Array}
     */
    childCount;

    /**
     * The single LOD level each node holds data for.
     *
     * @type {Int16Array}
     */
    nodeLevel;

    /**
     * Per node, the splat count of its own level and the summed splat counts of its children's
     * levels, for choosing a cut without visiting the children.
     *
     * @type {Float64Array}
     */
    nodeSplats;

    /**
     * @type {Float64Array}
     */
    childrenSplats;

    /**
     * Per node, how many nodes of its subtree, itself included, can render right now - their data
     * is loaded, or they have none. A subtree with none has nothing loaded to fall back on, which
     * lets a walk skip it without visiting it. Kept up to date as files load and unload.
     *
     * @type {Int32Array}
     */
    loadedBelow;

    /**
     * The nodes grouped by the file holding their data: the nodes of file `f` are
     * `_fileNodes[_fileNodeStart[f]]` up to `_fileNodes[_fileNodeStart[f + 1]]`.
     *
     * @type {Uint32Array}
     * @private
     */
    _fileNodes;

    /**
     * @type {Uint32Array}
     * @private
     */
    _fileNodeStart;

    /**
     * @type {{ url: string, lodLevel: number }[]}
     */
    files;

    /**
     * @type {number}
     */
    lodLevels;

    /**
     * The file URL of the container asset, used as the base for resolving relative URLs.
     *
     * @type {string}
     */
    assetFileUrl;

    /**
     * Resources of individual files, identified by their file index.
     *
     * @type {Map<number, GSplatResource>}
     */
    fileResources = new Map();

    /**
     * The desired form for each file, one of GSPLAT_FORM_*: full by default.
     *
     * @type {Uint8Array}
     */
    fileForm;

    /**
     * The form of each file's currently loaded resource, 0 while unloaded.
     *
     * @type {Uint8Array}
     */
    fileLoadedForm;

    /**
     * Monotonic version bumped whenever a unit resource is registered, upgraded, or released
     * directly on this octree (plan-driven pure-consumer path).
     *
     * @type {number}
     */
    resourceVersion = 0;

    /**
     * Optional callback fired with `unitIndex` when a directly-registered unit resource is
     * unloaded (for example on cooldown-0 world-state retire).
     *
     * @type {((unitIndex: number) => void)|null}
     */
    onUnitReleased = null;

    /**
     * File indices whose resources were supplied directly via {@link registerUnitResource} rather
     * than loaded through {@link assetLoader}.
     *
     * @type {Set<number>}
     * @private
     */
    _directResources = new Set();

    /**
     * Lazily allocated fallback ref-counted texture pool used by {@link upgradeUnitResourceParts}
     * when callers omit `options.texturePool`, ensuring reused textures stay alive across
     * superseded snapshot destruction.
     *
     * @type {GSplatTexturePool|null}
     * @private
     */
    _unitTexturePool = null;

    /**
     * Reference counts for each file by file index. Index is fileIndex, value is reference count.
     * When a file reaches zero references, it is scheduled for cooldown and unload.
     *
     * @type {Int32Array}
     */
    fileRefCounts;

    /**
     * Cooldown timers for files that reached zero references. Key is fileIndex, value is ticks
     * remaining.
     *
     * @type {Map<number, number>}
     */
    cooldowns = new Map();

    /**
     * The latest file requests of each instance of this octree, mapped to their load priority.
     * An instance replaces its own set on each of its LOD updates and keeps it in between, so the
     * requests of an instance whose camera is not re-evaluating LOD stay alive.
     *
     * @type {Map<object, Map<number, number>>}
     * @private
     */
    _requesters = new Map();

    /**
     * Files whose request changed since the last {@link GSplatOctree#flushRequests} - those in a
     * newly submitted set, and those an instance stopped requesting. Each is issued again at its
     * current highest priority, or withdrawn when no instance requests it any more.
     *
     * @type {Set<number>}
     * @private
     */
    _changedRequests = new Set();

    /**
     * Token of the last {@link GSplatOctree#updateCooldownTick} that advanced the cooldowns.
     *
     * @type {number|undefined}
     * @private
     */
    _cooldownToken;

    /**
     * Optional environment asset URL.
     *
     * @type {string|null}
     */
    environmentUrl = null;

    /**
     * Loaded environment resource.
     *
     * @type {GSplatResource|null}
     */
    environmentResource = null;

    /**
     * Reference count for environment usage.
     */
    environmentRefCount = 0;

    /**
     * Whether the splats were trained with anti-aliasing. Applies to every file resource and the
     * environment resource, whatever their own files say.
     *
     * @type {boolean}
     * @private
     */
    _antiAlias = false;

    /**
     * Asset loader used for loading/unloading resources.
     *
     * @type {GSplatAssetLoaderBase|null}
     */
    assetLoader = null;

    /**
     * Whether this octree has been destroyed.
     */
    destroyed = false;

    /**
     * Number of update ticks before unloading unused file resources. Set from GSplatParams.
     *
     * @private
     */
    cooldownTicks = 100;

    /**
     * @param {string} assetFileUrl - The file URL of the container asset.
     * @param {Object} data - The parsed manifest: `lodLevels`, `filenames`, and the nodes as a
     * `tree`, or as flat arrays in `nodes` (see GSplatOctree#_flattenTree for their names).
     */
    constructor(assetFileUrl, data) {

        this.lodLevels = data.lodLevels;
        this.assetFileUrl = assetFileUrl;

        // expand all file paths to full URLs upfront to avoid repeated joins later
        const baseDir = path.getDirectory(assetFileUrl);
        this.files = data.filenames.map(url => ({
            url: path.isRelativePath(url) ? path.join(baseDir, url) : url,
            lodLevel: -1
        }));

        // initialize per-file ref counts and form tracking
        this.fileRefCounts = new Int32Array(this.files.length);
        this.fileForm = new Uint8Array(this.files.length).fill(GSPLAT_FORM_FULL);
        this.fileLoadedForm = new Uint8Array(this.files.length);

        if (data.groups?.id) {
            this.groupCount = data.groups.id.length;
            this.groups = data.groups;
        }

        // parse optional environment field and resolve path
        if (data.environment) {
            this.environmentUrl = path.isRelativePath(data.environment) ?
                path.join(baseDir, data.environment) :
                data.environment;
        }

        // The nodes, breadth first, in flat arrays: a chunk-native store's binary index gives them
        // as they are (see GSplatChunkStoreParser), a manifest's tree is flattened into them, one
        // holding its data in the leaves only reorganized into a tree first.
        const nodes = data.nodes ?? this._flattenTree((data.hierarchical ? data : buildLodTree(data)).tree);
        this.nodeCount = nodes.level.length;
        this.parentIndex = nodes.parent;
        this.childStart = nodes.childStart;
        this.childCount = nodes.childCount;
        this.nodeLevel = nodes.level;
        this.nodeFile = nodes.file;
        this.nodeOffset = nodes.offset;
        this.nodeSplats = nodes.splats;
        this.nodeBoundsMinMax = nodes.bounds;
        if (data.store?.unitLevel) {
            const unitLevel = data.store.unitLevel;
            for (let u = 0; u < this.files.length && u < unitLevel.length; u++) {
                this.files[u].lodLevel = unitLevel[u];
            }
        } else {
            for (let n = 0; n < this.nodeCount; n++) {
                if (nodes.file[n] >= 0) this.files[nodes.file[n]].lodLevel = nodes.level[n];
            }
        }

        this._initHierarchyCounts();
        this._initFileBounds();
    }

    /**
     * Fills {@link GSplatOctree#fileBoundsMinMax}.
     *
     * @private
     */
    _initFileBounds() {
        const { nodeBoundsMinMax: nodeBounds, _fileNodes: fileNodes, _fileNodeStart: start } = this;
        const bounds = new Float32Array(this.files.length * 6);
        for (let f = 0; f < this.files.length; f++) {
            for (let i = start[f]; i < start[f + 1]; i++) {
                const b = fileNodes[i] * 6;
                for (let a = 0; a < 3; a++) {
                    const min = f * 6 + a;
                    const first = i === start[f];
                    bounds[min] = first ? nodeBounds[b + a] : Math.min(bounds[min], nodeBounds[b + a]);
                    bounds[min + 3] = first ? nodeBounds[b + a + 3] : Math.max(bounds[min + 3], nodeBounds[b + a + 3]);
                }
            }
        }
        this.fileBoundsMinMax = bounds;
    }

    /**
     * Fills the per-node counts.
     *
     * @private
     */
    _initHierarchyCounts() {
        const { nodeCount, nodeFile, parentIndex, childStart, childCount } = this;
        const own = this.nodeSplats;
        const children = new Float64Array(nodeCount);
        const loadedBelow = new Int32Array(nodeCount);

        // group the nodes by file: count the nodes of each file, then place them
        const fileNodeStart = new Uint32Array(this.files.length + 1);
        let withFile = 0;
        for (let n = 0; n < nodeCount; n++) {
            if (nodeFile[n] >= 0) {
                fileNodeStart[nodeFile[n] + 1]++;
                withFile++;
            }
        }
        for (let f = 0; f < this.files.length; f++) {
            fileNodeStart[f + 1] += fileNodeStart[f];
        }
        const fileNodes = new Uint32Array(withFile);
        const next = fileNodeStart.slice(0, this.files.length);
        for (let n = 0; n < nodeCount; n++) {
            if (nodeFile[n] >= 0) {
                fileNodes[next[nodeFile[n]]++] = n;
            }
        }

        // children are stored after their parent, so a reverse pass sees a subtree before its root
        for (let n = nodeCount - 1; n >= 0; n--) {
            for (let c = childStart[n], end = c + childCount[n]; c < end; c++) {
                children[n] += own[c];
            }

            // a node with no data needs nothing loaded to render
            if (nodeFile[n] < 0) {
                loadedBelow[n]++;
            }
            const parent = parentIndex[n];
            if (parent >= 0) {
                loadedBelow[parent] += loadedBelow[n];
            }
        }

        this.childrenSplats = children;
        this.loadedBelow = loadedBelow;
        this._fileNodes = fileNodes;
        this._fileNodeStart = fileNodeStart;
    }

    /**
     * Updates {@link GSplatOctree#loadedBelow} for a file that loaded or unloaded.
     *
     * @param {number} fileIndex - The file index.
     * @param {number} delta - 1 when the file loaded, -1 when it unloaded.
     * @private
     */
    _updateLoadedBelow(fileIndex, delta) {
        const { parentIndex, loadedBelow, _fileNodes: fileNodes, _fileNodeStart: start } = this;
        for (let i = start[fileIndex], end = start[fileIndex + 1]; i < end; i++) {
            for (let n = fileNodes[i]; n >= 0; n = parentIndex[n]) {
                loadedBelow[n] += delta;
            }
        }
    }

    /**
     * Destroys the octree and clears internal state. Does not force-unload loader-owned resources
     * as they may still be referenced by managers. Directly-registered unit resources are destroyed
     * safely via {@link GSplatResourceBase#destroy} (which defers if still referenced).
     */
    destroy() {
        // Mark as destroyed so instances can detect forced cleanup
        this.destroyed = true;

        // Safely destroy directly-registered unit resources (ref-count deferred if still rendering)
        if (this._directResources.size > 0) {
            for (const fileIndex of this._directResources) {
                const res = this.fileResources.get(fileIndex);
                res?.destroy?.();
            }
            this._directResources.clear();
        }

        // Clear internal state
        this.fileResources.clear();
        this.fileLoadedForm.fill(0);
        this.cooldowns.clear();
        this._requesters.clear();
        this._changedRequests.clear();
        this.onUnitReleased = null;
        this._unitTexturePool = null;

        // Destroy and clear references
        this.assetLoader?.destroy();
        this.assetLoader = null;
        this.environmentResource = null;
    }

    /**
     * Trace out per-LOD counts of currently loaded file resources.
     *
     * @private
     */
    _traceLodCounts() {
        Debug.call(() => {
            if (!Tracing.get(TRACEID_OCTREE_RESOURCES)) return;

            const loadedCounts = new Map();
            for (const fileIndex of this.fileResources.keys()) {
                const lod = this.files[fileIndex].lodLevel;
                loadedCounts.set(lod, (loadedCounts.get(lod) || 0) + 1);
            }

            // report all LODs from 0..lodLevels-1
            const maxLod = Math.max(0, this.lodLevels - 1);
            const loadedSummary = Array.from({ length: maxLod + 1 }, (_, i) => loadedCounts.get(i) || 0).join(' / ');
            Debug.trace(TRACEID_OCTREE_RESOURCES, `${this.assetFileUrl}: LOD resources in memory: ${loadedSummary}`);
        });
    }

    /**
     * Flattens a manifest's tree: every node below the root, breadth first, into the arrays the
     * octree keeps (the root holds no data, its children are the top level nodes). Each node holds
     * the single LOD level `level` of its `lods`; the other levels a manifest lists for a node only
     * name the level of their file.
     *
     * @param {Object} tree - The root of the tree.
     * @returns {{ parent: Int32Array, childStart: Int32Array, childCount: Int32Array, level: Int16Array,
     * file: Int32Array, offset: Uint32Array, splats: Float64Array, bounds: Float32Array }} The nodes.
     * @private
     */
    _flattenTree(tree) {
        const nodes = [];
        const parents = [];
        const starts = [];
        const counts = [];

        for (const child of tree.children ?? []) {
            nodes.push(child);
            parents.push(-1);
        }

        for (let i = 0; i < nodes.length; i++) {
            const children = nodes[i].children ?? [];
            starts.push(nodes.length);
            counts.push(children.length);
            for (const child of children) {
                nodes.push(child);
                parents.push(i);
            }
        }

        const nodeCount = nodes.length;
        const level = new Int16Array(nodeCount);
        const file = new Int32Array(nodeCount);
        const offset = new Uint32Array(nodeCount);
        const splats = new Float64Array(nodeCount);
        const bounds = new Float32Array(nodeCount * 6);
        for (let i = 0; i < nodeCount; i++) {
            const { lods = {}, bound } = nodes[i];
            level[i] = nodes[i].level;
            for (const key in lods) {
                this.files[lods[key].file].lodLevel = Number(key);
            }
            // A level listed with no splats has nothing to load: give it no file, the same as a
            // level the manifest omits, so nothing downstream places or fetches it.
            const lodData = lods[level[i]];
            const count = lodData?.count || 0;
            file[i] = lodData && count > 0 ? lodData.file : -1;
            offset[i] = lodData?.offset || 0;
            splats[i] = count;
            bounds.set(bound.min, i * 6);
            bounds.set(bound.max, i * 6 + 3);
        }
        return {
            parent: Int32Array.from(parents),
            childStart: Int32Array.from(starts),
            childCount: Int32Array.from(counts),
            level,
            file,
            offset,
            splats,
            bounds
        };
    }

    getFileResource(fileIndex) {
        return this.fileResources.get(fileIndex);
    }

    /**
     * Returns the currently loaded {@link GSPLAT_FORM_POINTS|GSPLAT_FORM_*} level of a unit
     * (0 when not resident).
     *
     * @param {number} unitIndex - Unit / file index.
     * @returns {number} Loaded form level.
     */
    getUnitForm(unitIndex) {
        return this.fileLoadedForm[unitIndex] ?? 0;
    }

    /**
     * Directly registers (or replaces for an in-place form upgrade) a ready GPU resource for a
     * unit on a plan-driven store. The engine consumes the resource without touching
     * {@link GSplatAssetLoader}. Any superseded direct resource is destroyed safely via
     * {@link GSplatResourceBase#destroy} (deferring if still in a live world state).
     *
     * @param {number} unitIndex - Unit / file index.
     * @param {GSplatResource} resource - Ready resource to install.
     * @param {number} [form] - One of GSPLAT_FORM_POINTS..GSPLAT_FORM_FULL.
     */
    registerUnitResource(unitIndex, resource, form = GSPLAT_FORM_FULL) {
        Debug.assert(unitIndex >= 0 && unitIndex < this.files.length);
        if (this.destroyed || !resource) {
            resource?.destroy?.();
            return;
        }

        resource.antiAlias = this._antiAlias;
        resource.releaseTextureSources?.();

        const prev = this.fileResources.get(unitIndex);
        const wasDirect = this._directResources.has(unitIndex);
        this.fileResources.set(unitIndex, resource);
        this._directResources.add(unitIndex);
        this.fileLoadedForm[unitIndex] = form;
        this.cooldowns.delete(unitIndex);

        if (!prev) {
            this._updateLoadedBelow(unitIndex, 1);
            this._traceLodCounts();
        } else if (prev !== resource && wasDirect) {
            prev.destroy?.();
        }

        this.resourceVersion++;
    }

    /**
     * Upgrades a unit's resource in place by merging newly arrived component textures onto its
     * currently resident textures (reusing `centers` with zero GPU readback) and registering the
     * resulting immutable {@link GSplatSogResource} snapshot.
     *
     * @param {number} unitIndex - Unit / file index.
     * @param {import('../../platform/graphics/graphics-device.js').GraphicsDevice} device - Graphics device.
     * @param {object} meta - Unit SOG v2 meta.
     * @param {object} nextParts - Newly decoded component textures to merge in.
     * @param {number} [form] - Target GSPLAT_FORM_* level (inferred if omitted).
     * @param {object} [options] - Optional `texturePool`, `centers`, `url`.
     * @returns {{ resource: GSplatResource, form: number }} Installed resource and form.
     */
    upgradeUnitResourceParts(unitIndex, device, meta, nextParts, form, options = {}) {
        Debug.assert(unitIndex >= 0 && unitIndex < this.files.length);
        const prev = this.fileResources.get(unitIndex);
        const prevData = prev?.gsplatData;
        const texturePool = options.texturePool ?? (this._unitTexturePool ??= new GSplatTexturePool());
        if (prevData && !prevData.textureHandle) {
            // Adopt unpooled textures into the pool before building the upgraded snapshot so
            // destroying `prev` decrements their refcounts instead of destroying shared textures.
            prevData.textureHandle = texturePool.createHandle([
                prevData.means_l,
                prevData.means_u,
                prevData.sh0,
                prevData.quats,
                prevData.scales,
                prevData.sh_labels,
                prevData.sh_centroids
            ]);
        }
        const merged = {
            means_l: nextParts.means_l ?? prevData?.means_l ?? null,
            means_u: nextParts.means_u ?? prevData?.means_u ?? null,
            sh0: nextParts.sh0 ?? prevData?.sh0 ?? null,
            quats: nextParts.quats ?? prevData?.quats ?? null,
            scales: nextParts.scales ?? prevData?.scales ?? null,
            sh_labels: nextParts.sh_labels ?? prevData?.sh_labels ?? null,
            sh_centroids: nextParts.sh_centroids ?? prevData?.sh_centroids ?? null
        };
        const centers = options.centers ?? prev?.centers ?? null;
        const built = createChunkStoreUnitResource(device, meta, merged, {
            ...options,
            texturePool,
            url: options.url ?? this.files[unitIndex]?.url ?? '',
            centers,
            form
        });
        this.registerUnitResource(unitIndex, built.resource, built.form);
        return built;
    }

    /**
     * Releases a directly-registered unit resource. When `force` is false (the default), skips
     * unloading if any instance still holds a reference to the unit; when `force` is true,
     * unloads unconditionally (deferred GPU destruction protects any in-flight world state).
     *
     * @param {number} unitIndex - Unit / file index.
     * @param {boolean} [force] - Whether to unload even if referenced.
     * @returns {boolean} True if the unit was unloaded.
     */
    releaseUnitResource(unitIndex, force = false) {
        Debug.assert(unitIndex >= 0 && unitIndex < this.files.length);
        if (!this._directResources.has(unitIndex)) {
            return false;
        }
        if (!force && this.fileRefCounts[unitIndex] > 0) {
            return false;
        }
        this.cooldowns.delete(unitIndex);
        this.unloadResource(unitIndex);
        return true;
    }

    /**
     * Increments reference count for a file by index and cancels any pending cooldown.
     *
     * @param {number} fileIndex - Index of the file in `files` array.
     */
    incRefCount(fileIndex) {
        Debug.assert(fileIndex >= 0 && fileIndex < this.files.length);

        const count = this.fileRefCounts[fileIndex] + 1;
        this.fileRefCounts[fileIndex] = count;

        // cancel any pending cooldown
        this.cooldowns.delete(fileIndex);
    }

    /**
     * Decrements reference count for a file by index. When it reaches zero, either unload
     * immediately (if cooldownTicks is 0) or schedule for cooldown.
     *
     * @param {number} fileIndex - Index of the file in `files` array.
     * @param {number} cooldownTicks - Number of update ticks before unloading when unused. If 0,
     * unload immediately.
     */
    decRefCount(fileIndex, cooldownTicks) {
        Debug.assert(fileIndex >= 0 && fileIndex < this.files.length);

        const count = this.fileRefCounts[fileIndex] - 1;
        this.fileRefCounts[fileIndex] = count;
        Debug.assert(count >= 0);

        // When ref count reaches zero
        if (count === 0) {
            if (cooldownTicks === 0) {
                // Unload immediately (e.g., during device loss)
                this.unloadResource(fileIndex);
            } else {
                // Schedule for cooldown
                this.cooldowns.set(fileIndex, cooldownTicks);
            }
        }
    }

    /**
     * Unloads a resource for a file index if currently loaded.
     *
     * @param {number} fileIndex - Index of the file in `files` array.
     */
    unloadResource(fileIndex) {
        Debug.assert(fileIndex >= 0 && fileIndex < this.files.length);

        // Plan-driven directly-registered unit: destroy safely and notify client fetcher
        if (this._directResources.delete(fileIndex)) {
            const wasReferenced = this.fileRefCounts[fileIndex] > 0;
            const res = this.fileResources.get(fileIndex);
            this.fileResources.delete(fileIndex);
            this.fileLoadedForm[fileIndex] = 0;
            if (res) {
                this._updateLoadedBelow(fileIndex, -1);
                res.destroy?.();
                this._traceLodCounts();
            }
            if (wasReferenced) {
                this.resourceVersion++;
            }
            this.onUnitReleased?.(fileIndex);
            return;
        }

        // If octree was destroyed, assetLoader is null - nothing to unload
        if (!this.assetLoader) {
            return;
        }

        const fullUrl = this.files[fileIndex].url;

        // Always call unload - it handles loaded, loading, and queued resources
        this.assetLoader.unload(fullUrl);

        // Clean up loaded resource if present
        if (this.fileResources.has(fileIndex)) {
            this.fileResources.delete(fileIndex);
            this.fileLoadedForm[fileIndex] = 0;
            this._updateLoadedBelow(fileIndex, -1);

            // trace updated LOD counts after change
            this._traceLodCounts();
        }
    }

    /**
     * Advances cooldowns for zero-ref files and unloads those whose timers expired.
     *
     * @param {number} cooldownTicks - Number of ticks for new cooldowns, synced from GSplatParams.
     * @param {number} [token] - Per-frame token. Every world using this octree ticks it, one per
     * camera and layer, so a repeated token is ignored to advance the cooldowns once per frame.
     * When omitted, every call advances them.
     */
    updateCooldownTick(cooldownTicks, token) {
        if (token !== undefined) {
            if (token === this._cooldownToken) {
                return;
            }
            this._cooldownToken = token;
        }

        this.cooldownTicks = cooldownTicks;

        if (this.cooldowns.size > 0) {
            this.cooldowns.forEach((remaining, fileIndex) => {
                if (remaining <= 1) {

                    // just a safety to avoid unloading a file that was re-referenced
                    if (this.fileRefCounts[fileIndex] === 0) {
                        this.unloadResource(fileIndex);
                    }
                    _toDelete.push(fileIndex);
                } else {

                    // decrement cooldown timer
                    this.cooldowns.set(fileIndex, remaining - 1);
                }
            });

            // delete them from the cooldowns map
            _toDelete.forEach(idx => this.cooldowns.delete(idx));
            _toDelete.length = 0;
        }
    }

    /**
     * Immediately unloads any zero-referenced files in cooldown or memory that no instance
     * currently requests. Used after narrowing node visibility so excluded tiles leave VRAM
     * promptly even when rendering is idle-gated.
     */
    evictUnreferenced() {
        if (!this.assetLoader && this._directResources.size === 0) {
            return;
        }
        this.cooldowns.forEach((_, fileIndex) => {
            if (this.fileRefCounts[fileIndex] === 0 && this._getRequestPriority(fileIndex) === undefined) {
                _toDelete.push(fileIndex);
            }
        });
        for (const fileIndex of this.fileResources.keys()) {
            if (this.fileRefCounts[fileIndex] === 0 &&
                !this.cooldowns.has(fileIndex) &&
                this._getRequestPriority(fileIndex) === undefined) {
                _toDelete.push(fileIndex);
            }
        }
        for (let i = 0; i < _toDelete.length; i++) {
            const fileIndex = _toDelete[i];
            this.cooldowns.delete(fileIndex);
            this.unloadResource(fileIndex);
        }
        _toDelete.length = 0;
    }

    /**
     * Sets whether the splats were trained with anti-aliasing, for the loaded resources and the
     * ones still to load.
     *
     * @type {boolean}
     */
    set antiAlias(value) {
        this._antiAlias = value;
        for (const res of this.fileResources.values()) {
            res.antiAlias = value;
        }
        if (this.environmentResource) {
            this.environmentResource.antiAlias = value;
        }
    }

    /**
     * Gets whether the splats were trained with anti-aliasing.
     *
     * @type {boolean}
     */
    get antiAlias() {
        return this._antiAlias;
    }

    /**
     * Checks whether a file has finished loading, and stores its resource if so.
     *
     * @param {number} fileIndex - The index of the file in the `files` array.
     * @returns {boolean} True if the file is loaded.
     */
    pollFileResource(fileIndex) {
        Debug.assert(fileIndex >= 0 && fileIndex < this.files.length);

        // resource already loaded
        if (this.fileResources.has(fileIndex)) {
            return true;
        }

        // If octree was destroyed, assetLoader is null - nothing is loading
        if (!this.assetLoader) {
            return false;
        }

        // Check if the resource is now available from the asset loader
        const res = this.assetLoader.getResource(this.files[fileIndex].url);
        if (res) {
            res.antiAlias = this._antiAlias;
            this.fileResources.set(fileIndex, res);
            this.fileLoadedForm[fileIndex] = this.fileForm[fileIndex];
            this._updateLoadedBelow(fileIndex, 1);

            // The octree fully re-creates these resources on device loss, so the CPU-side
            // ImageBitmap sources retained on the textures are not needed for re-upload.
            res.releaseTextureSources?.();

            // if the file finished loading and is no longer needed, schedule a cooldown
            if (this.fileRefCounts[fileIndex] === 0) {
                this.cooldowns.set(fileIndex, this.cooldownTicks);
            }

            // trace updated LOD counts after change
            this._traceLodCounts();

            return true;
        }

        return false;
    }

    /**
     * Ensures a file resource is loaded and available. This function:
     * - Starts loading if not already started
     * - Checks if loading completed and stores the resource if available
     *
     * A load it starts or continues keeps whatever priority it was last requested with.
     *
     * @param {number} fileIndex - The index of the file in the `files` array.
     */
    ensureFileResource(fileIndex) {
        if (!this.pollFileResource(fileIndex) && this.assetLoader) {
            // Start/continue loading (asset loader handles duplicates internally)
            this.assetLoader.load(this.files[fileIndex].url);
        }
    }

    /**
     * Replaces the file requests of one instance of this octree - the files it waits for, mapped to
     * their load priority. Nothing is loaded until {@link GSplatOctree#flushRequests}, which lets
     * every instance sharing this octree contribute before the requests are ordered.
     *
     * @param {object} requester - The instance the requests belong to.
     * @param {Map<number, number>} requests - File indices mapped to their load priority, higher
     * loads first. Copied, so the caller may reuse the map.
     */
    submitRequests(requester, requests) {
        let latest = this._requesters.get(requester);
        if (!latest) {
            latest = new Map();
            this._requesters.set(requester, latest);
        }

        // both the files the requester dropped and the ones it keeps are reconsidered
        const changed = this._changedRequests;
        for (const fileIndex of latest.keys()) {
            changed.add(fileIndex);
        }

        latest.clear();
        for (const [fileIndex, priority] of requests) {
            latest.set(fileIndex, priority);
            changed.add(fileIndex);
        }
    }

    /**
     * Removes all file requests of an instance of this octree, when the instance is destroyed. This
     * takes effect straight away, as there may be no later {@link GSplatOctree#flushRequests} to
     * apply it: the files no other instance requests are withdrawn, and the rest are re-issued at
     * the highest priority the remaining instances give them.
     *
     * @param {object} requester - The instance the requests belong to.
     * @param {boolean} unloadNow - When true, a withdrawn download already in progress is unloaded
     * right away instead of after a cooldown.
     */
    removeRequests(requester, unloadNow) {
        const latest = this._requesters.get(requester);
        if (!latest) {
            return;
        }
        this._requesters.delete(requester);

        for (const fileIndex of latest.keys()) {
            if (!this.fileResources.has(fileIndex)) {
                const priority = this._getRequestPriority(fileIndex);
                if (priority === undefined) {
                    this._changedRequests.delete(fileIndex);
                    this._withdrawRequest(fileIndex, unloadNow);
                } else {
                    // still wanted by another instance, which may have given it a lower priority.
                    // This only changes the priority of a queued load.
                    this.assetLoader?.load(this.files[fileIndex].url, priority);
                }
            }
        }
    }

    /**
     * Issues the requests that changed since the last flush to the asset loader, each at the
     * highest priority any instance gives it and highest first, and withdraws the files no
     * instance requests any more.
     *
     * Every instance re-requests each file it still waits for on every LOD update, so a file no
     * instance's latest requests contain is no longer wanted. If it is still queued it is simply
     * dropped, as nothing has been fetched yet. A download already in progress is left to finish -
     * canceling it would waste the transfer if the camera swings back - and if nothing references
     * the file it gets a cooldown, so it is released once the cooldown expires unless it is
     * requested again.
     * @param {boolean} [unloadWithdrawn] - When true, immediately unload withdrawn downloads that
     * have zero references instead of waiting on a cooldown.
     */
    flushRequests(unloadWithdrawn = false) {
        const changed = this._changedRequests;
        if (changed.size === 0) {
            return;
        }

        const loader = this.assetLoader;
        if (loader) {
            for (const fileIndex of changed) {
                if (!this.fileResources.has(fileIndex)) {
                    const priority = this._getRequestPriority(fileIndex);
                    if (priority === undefined) {
                        this._withdrawRequest(fileIndex, unloadWithdrawn);
                    } else {
                        _requestOrder.push(fileIndex);
                        _requestPriority.set(fileIndex, priority);
                    }
                }
            }

            // Issue highest priority first. A free download slot goes to the first request that
            // reaches it, the loader only orders the requests it has to queue.
            _requestOrder.sort((a, b) => _requestPriority.get(b) - _requestPriority.get(a));

            for (let i = 0; i < _requestOrder.length; i++) {
                const fileIndex = _requestOrder[i];

                // wanted again, so cancel a cooldown a withdrawn request left behind
                if (this.fileRefCounts[fileIndex] === 0) {
                    this.cooldowns.delete(fileIndex);
                }

                loader.load(this.files[fileIndex].url, _requestPriority.get(fileIndex));
            }
            _requestOrder.length = 0;
            _requestPriority.clear();
        }

        changed.clear();
    }

    /**
     * Returns the highest load priority any instance requests a file with.
     *
     * @param {number} fileIndex - The index of the file in the `files` array.
     * @returns {number|undefined} The priority, or undefined when no instance requests the file.
     * @private
     */
    _getRequestPriority(fileIndex) {
        let best;
        for (const requests of this._requesters.values()) {
            const priority = requests.get(fileIndex);
            if (priority !== undefined && (best === undefined || priority > best)) {
                best = priority;
            }
        }
        return best;
    }

    /**
     * Withdraws the load of a file no instance requests any more. A queued load is dropped. One
     * already in progress is left running, and if nothing references the file it is unloaded -
     * after a cooldown, or right away when asked to.
     *
     * @param {number} fileIndex - The index of the file in the `files` array.
     * @param {boolean} unloadNow - Unload an unreferenced download right away.
     * @private
     */
    _withdrawRequest(fileIndex, unloadNow) {
        const loader = this.assetLoader;
        if (!loader || loader.dequeue(this.files[fileIndex].url)) {
            return;
        }

        if (this.fileRefCounts[fileIndex] === 0) {
            if (unloadNow) {
                this.unloadResource(fileIndex);
            } else if (!this.cooldowns.has(fileIndex)) {
                this.cooldowns.set(fileIndex, this.cooldownTicks);
            }
        }
    }

    /**
     * Increments reference count for environment.
     */
    incEnvironmentRefCount() {
        this.environmentRefCount++;
    }

    /**
     * Decrements reference count for environment. When it reaches zero, immediately unload.
     */
    decEnvironmentRefCount() {
        this.environmentRefCount--;
        Debug.assert(this.environmentRefCount >= 0);

        // unload immediately when reaching zero
        if (this.environmentRefCount === 0) {
            this.unloadEnvironmentResource();
        }
    }

    /**
     * Ensures environment resource is loaded and available.
     */
    ensureEnvironmentResource() {
        // If octree was destroyed, don't load anything
        if (!this.assetLoader) {
            return;
        }

        // no environment configured
        if (!this.environmentUrl) {
            return;
        }

        // resource already loaded
        if (this.environmentResource) {
            return;
        }

        // Check if the resource is now available from the asset loader
        const res = this.assetLoader.getResource(this.environmentUrl);
        if (res) {
            res.antiAlias = this._antiAlias;
            this.environmentResource = res;

            // if loaded but not needed, immediately unload
            if (this.environmentRefCount === 0) {
                this.unloadEnvironmentResource();
            }

            return;
        }

        // Start/continue loading (asset loader handles duplicates internally)
        this.assetLoader.load(this.environmentUrl);
    }

    /**
     * Unloads environment resource if currently loaded.
     */
    unloadEnvironmentResource() {
        // If octree was destroyed, assetLoader is null - nothing to unload
        if (!this.assetLoader) {
            return;
        }

        if (this.environmentResource && this.environmentUrl) {
            this.assetLoader.unload(this.environmentUrl);
            this.environmentResource = null;
        }
    }
}

export { GSplatOctree };
