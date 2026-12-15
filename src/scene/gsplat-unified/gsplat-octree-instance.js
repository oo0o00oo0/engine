import { Debug } from '../../core/debug.js';
import { Color } from '../../core/math/color.js';
import { math } from '../../core/math/math.js';
import { Mat4 } from '../../core/math/mat4.js';
import { Vec2 } from '../../core/math/vec2.js';
import { Vec3 } from '../../core/math/vec3.js';
import { BoundingBox } from '../../core/shape/bounding-box.js';
import { GSplatPlacement } from './gsplat-placement.js';
import { GsplatAllocId } from './gsplat-alloc-id.js';
import { getLodDebugColors, lodDebugColorIndex } from './gsplat-lod-colors.js';
import { GSPLAT_FORM_FULL, GSPLAT_FORM_NONE } from './constants.js';
import { GSPLAT_DEBUG_NODE_AABBS, PROJECTION_ORTHOGRAPHIC } from '../constants.js';

/**
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { GraphNode } from '../graph-node.js'
 * @import { GSplatOctree } from './gsplat-octree.js'
 * @import { EventHandle } from '../../core/event-handle.js'
 */

const _invWorldMat = new Mat4();

// a file's drawn nodes as `offset * nodeCount + node`, sorted to find contiguous runs (exact as
// doubles: offsets within a file times the node count stay far below 2^53)
let _runKeys = new Float64Array(64);

const _tempCompletedUrls = [];
const _tempDebugAabb = new BoundingBox();
const _tempDebugNodeAabb = new BoundingBox();
const _tempDebugMin = new Vec3();
const _tempDebugMax = new Vec3();
const _debugWaitingColor = new Color(0.45, 0.45, 0.45);

// tan(22.5deg) for the engine's default 45-degree vertical FOV, used as the FOV compensation reference
const REF_TAN_HALF_FOV = Math.tan(22.5 * math.DEG_TO_RAD);

// Load priority tiers, see GSplatOctreeInstance#requestFile. A tier's priorities lie in
// [tier, tier + 1), so a higher tier always loads first.
const LOAD_TIER_PREFETCH = 0;
const LOAD_TIER_SWITCH = 1;
const LOAD_TIER_VISIBLE = 2;

// How the cut walk reaches a node, see GSplatOctreeInstance#_applyTreeCut. A node whose region an
// ancestor renders is never reached.
const CUT_ACTIVE = 1;       // the node's region renders as its LOD asks for
const CUT_FALLBACK = 2;     // the node's region renders whatever is loaded, until an ancestor loads

class GSplatOctreeInstance {
    /** @type {GSplatOctree} */
    octree;

    /** @type {GSplatPlacement} */
    placement;

    /** @type {Set<GSplatPlacement>} */
    activePlacements = new Set();

    /** @type {boolean} */
    dirtyModifiedPlacements = false;

    /**
     * Set to true when placements are added or removed, signaling that the manager needs to
     * create a new world state and trigger a full work buffer rebuild.
     */
    dirtyPlacementSetChanged = false;

    /** @type {GraphicsDevice} */
    device;

    /**
     * Per node, the LOD level being rendered, -1 when not rendered.
     *
     * @type {Int8Array}
     */
    nodeLod;

    /**
     * Per node, the squared world-space distance from the camera, with the FOV compensation and
     * the behind-camera penalty folded in, see {@link GSplatOctreeInstance#measureTreeNode}. Then,
     * at the merged intervals' bounds index `nodeCount + fileIndex`, the nearest of the file's
     * drawn nodes under a chunk plan.
     *
     * @type {Float64Array}
     */
    nodeDistSq;

    /**
     * Per node, the camera translation accumulated for the SH colour update threshold.
     *
     * @type {Float32Array}
     */
    nodeColorTranslation;

    /**
     * Per node, its allocation identifier for persistent work buffer allocation tracking.
     *
     * @type {Uint32Array}
     */
    nodeAllocId;

    /**
     * Per file, its drawn intervals with contiguous nodes merged ({@link getCoalescedIntervals}),
     * or null until asked for again after its intervals, resource or render form change.
     *
     * @type {({ intervals: number[], allocIds: number[], nodeIndices: number[], boundsIndices: number[], totalSplats: number }|null)[]}
     * @private
     */
    _coalescedRuns;

    /**
     * Array of current placements per file. Index is fileIndex, value is GSplatPlacement or null.
     * Value null indicates file is not used / no placement.
     *
     * @type {(GSplatPlacement|null)[]}
     */
    filePlacements;

    /**
     * Set of pending file loads (file indices).
     *
     * @type {Set<number>}
     */
    pending = new Set();

    /**
     * Files that became unused by this instance this update. Each entry represents a single decRef.
     *
     * @type {Set<number>}
     */
    removedCandidates = new Set();

    /**
     * Minimum allowed LOD index for this instance, clamped to valid octree bounds.
     */
    rangeMin = 0;

    /**
     * Maximum allowed LOD index for this instance, clamped to valid octree bounds.
     */
    rangeMax = 0;

    /**
     * Previous node position at which LOD was last updated. This is used to determine if LOD needs
     * to be updated as the octree splat moves.
     */
    previousPosition = new Vec3();

    /**
     * Set when a resource has completed loading and LOD should be re-evaluated.
     */
    needsLodUpdate = false;

    /**
     * The octree loader's settled count as this instance last took its loads up.
     *
     * @private
     */
    _settledSeen = 0;

    /**
     * The octree's direct resource version as this instance last observed it (plan-driven stores).
     *
     * @private
     */
    _resourceVersionSeen = 0;

    /**
     * Active direct chunk draw plan (`{ targetLevel, floorLevel, form, floorForm }`) for plan-driven stores,
     * or null when using the legacy distance-cut scheduler.
     *
     * @type {{ targetLevel: ArrayLike<number>, floorLevel: ArrayLike<number>|null, form: ArrayLike<number>|null, floorForm: ArrayLike<number>|null }|null}
     * @private
     */
    _chunkPlan = null;

    /**
     * Units held resident (e.g. non-drawn floor units) by the active chunk plan.
     *
     * @type {Int32Array|null}
     * @private
     */
    _planHeld = null;

    /** @private */
    _planHeldCount = 0;

    /** @private */
    _planHeldNext = null;

    /** @private */
    _planHeldStamp = null;

    /** @private */
    _planHeldFlag = null;

    /**
     * Tracks prefetched file indices that are being loaded without active placements, rebuilt on
     * every LOD update. When any completes, we trigger LOD re-evaluation to allow promotion.
     *
     * @type {Set<number>}
     */
    prefetchPending = new Set();

    /**
     * Files this instance waits for, mapped to their load priority. Rebuilt on every LOD update
     * and submitted to the octree, which combines the requests of all its instances.
     *
     * @type {Map<number, number>}
     * @private
     */
    _fileRequests = new Map();

    /**
     * Camera position and forward in octree local space, everything that scales a node's distance
     * squared, and the behind-camera penalty, as {@link GSplatOctreeInstance#prepareDistances} set
     * them for the current LOD update.
     *
     * @type {Vec3}
     * @private
     */
    _cameraPos = new Vec3();

    /**
     * @type {Vec3}
     * @private
     */
    _cameraFwd = new Vec3(0, 0, -1);

    /** @private */
    _distanceScaleSq = 1;

    /** @private */
    _penalty = 0;

    /**
     * Number of the current cut through the octree, chosen by GSplatBudgetBalancer#balance. The
     * per-node state of a cut is valid for the nodes stamped with it, so nothing has to be cleared
     * between cuts.
     *
     * @type {number}
     */
    treeStamp = 0;

    /**
     * Per node, the {@link GSplatOctreeInstance#treeStamp} of the last cut that refined it.
     *
     * @type {Uint32Array|null}
     */
    treeRefined = null;

    /**
     * Per node, its position on the allocator's scale axis in the last cut that reached it, see
     * GSplatBudgetBalancer.
     *
     * @type {Float64Array|null}
     */
    treePosition = null;

    /**
     * The size of a band and this instance's offset on the allocator's scale axis, for the
     * current cut.
     *
     * @type {number}
     */
    treeStep = 1;

    /** @type {number} */
    treeOffset = 0;

    /**
     * Where on the scale axis the current cut stopped: the switch points before it are taken.
     *
     * @type {number}
     */
    treeCutStop = Infinity;

    /**
     * Memoized per-node answers of the current cut's walk - whether a node is loaded, can render its
     * region from loaded data, or can render it within the underfill limit - each valid where its
     * stamp is the current {@link GSplatOctreeInstance#treeStamp}.
     *
     * @type {Uint32Array|null}
     * @private
     */
    _treeLoadedStamp = null;

    /** @private */
    _treeLoaded = null;

    /** @private */
    _treeCoverStamp = null;

    /** @private */
    _treeCover = null;

    /** @private */
    _treeWithinStamp = null;

    /** @private */
    _treeWithin = null;

    /**
     * Stack of the cut's walk, its nodes and how the walk reached them, one of the CUT_* values.
     *
     * @type {Int32Array|null}
     * @private
     */
    _treeStack = null;

    /** @private */
    _treeStackState = null;

    /**
     * The nodes the last cut rendered, and those the current one renders, so applying a cut only
     * touches the nodes it changes.
     *
     * @type {Int32Array|null}
     * @private
     */
    _drawn = null;

    /** @private */
    _drawnCount = 0;

    /** @private */
    _drawnNext = null;

    /**
     * The nodes the last cut asked for whose data is not loaded yet, drawn by the node AABB debug
     * view. Recorded in debug builds only.
     *
     * @type {Int32Array|null}
     * @private
     */
    _debugWaiting = null;

    /** @private */
    _debugWaitingCount = 0;

    /**
     * Per node, the {@link GSplatOctreeInstance#treeStamp} of the last cut that rendered it.
     *
     * @type {Uint32Array|null}
     * @private
     */
    _drawStamp = null;

    /**
     * The loaded files the last cut holds a reference to without rendering them: the finer data
     * of a region a coarser node renders in place of until the rest of that data loads. So data
     * that loads first is not unloaded by its cooldown while it waits for the rest.
     *
     * @type {Int32Array|null}
     * @private
     */
    _retained = null;

    /** @private */
    _retainedCount = 0;

    /** @private */
    _retainedNext = null;

    /** @private */
    _retainedNextCount = 0;

    /**
     * Per file, the {@link GSplatOctreeInstance#treeStamp} of the last cut that retained it.
     *
     * @type {Uint32Array|null}
     * @private
     */
    _retainStamp = null;

    /**
     * Per-file, 1 while this instance holds a reference to it in {@link GSplatOctreeInstance#_retained}.
     *
     * @type {Uint8Array|null}
     * @private
     */
    _retainHeld = null;

    /**
     * Optional per-node visibility mask (`0` = excluded, `1` = visible). When null, all nodes
     * are visible. Kept ancestor-closed so any visible node has visible ancestors.
     *
     * @type {Uint8Array|null}
     */
    nodeVisibility = null;

    /**
     * Per-node count of direct visible children when {@link nodeVisibility} is active.
     *
     * @type {Int32Array|null}
     * @private
     */
    _visibleChildCount = null;

    /**
     * Per-node summed splat count of direct visible children when {@link nodeVisibility} is active.
     *
     * @type {Float64Array|null}
     * @private
     */
    _visibleChildrenSplats = null;

    /**
     * Set when node visibility narrows so unreferenced files leave VRAM immediately instead of
     * waiting for cooldown ticks under idle-gated rendering.
     *
     * @type {boolean}
     * @private
     */
    _evictUnreferenced = false;

    /**
     * Whether this instance is driven by a direct chunk draw plan ({@link setChunkPlan}),
     * bypassing the legacy budget balancer and distance tree-cut path.
     *
     * @type {boolean}
     */
    get hasChunkPlan() {
        return this._chunkPlan !== null;
    }

    /**
     * Active direct chunk draw plan set via {@link setChunkPlan}, or null when legacy octree
     * streaming is active.
     *
     * @type {{ targetLevel: ArrayLike<number>, floorLevel: ArrayLike<number>|null, form: ArrayLike<number>|null, floorForm: ArrayLike<number>|null }|null}
     */
    get chunkPlan() {
        return this._chunkPlan;
    }

    /**
     * Returns the count of resources pending load or prefetch, including environment if loading.
     *
     * @type {number}
     */
    get pendingLoadCount() {
        let count = this.pending.size + this.prefetchPending.size;

        // Add environment if it's configured but not yet loaded
        if (this.octree.environmentUrl && !this.environmentPlacement) {
            count++;
        }

        return count;
    }

    /**
     * Environment placement.
     *
     * @type {GSplatPlacement|null}
     */
    environmentPlacement = null;

    /**
     * Event handle for device lost event.
     *
     * @type {EventHandle|null}
     * @private
     */
    _deviceLostEvent = null;


    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {GSplatOctree} octree - The octree.
     * @param {GSplatPlacement} placement - The placement.
     */
    constructor(device, octree, placement) {
        this.device = device;
        this.octree = octree;
        this.placement = placement;

        const nodeCount = octree.nodeCount;
        this.nodeLod = new Int8Array(nodeCount).fill(-1);
        this.nodeDistSq = new Float64Array(nodeCount + octree.files.length);
        this.nodeColorTranslation = new Float32Array(nodeCount);
        this.nodeAllocId = new Uint32Array(nodeCount);
        for (let i = 0; i < nodeCount; i++) {
            this.nodeAllocId[i] = GsplatAllocId.get();
        }

        // Initialize file placements array
        const numFiles = octree.files.length;
        this.filePlacements = new Array(numFiles).fill(null);
        this._coalescedRuns = new Array(numFiles).fill(null);

        // Handle environment if configured
        if (octree.environmentUrl) {
            octree.incEnvironmentRefCount();
            octree.ensureEnvironmentResource();
        }

        // Register device lost handler
        this._deviceLostEvent = device.on('devicelost', this._onDeviceLost, this);
    }

    /**
     * Destroys this octree instance and clears internal references.
     *
     * @param {boolean} [skipRefCounting] - When true, skip decrementing file ref counts
     * on the octree. Used when the caller handles ref counting externally via pendingReleases
     * (e.g. during world state updates where decrements must be deferred).
     */
    destroy(skipRefCounting = false) {
        if (this.octree && !this.octree.destroyed) {
            // Withdraw this instance's file requests. A file another instance still requests, for
            // another camera for example, keeps loading. Without deferred ref counting nothing
            // releases an unreferenced download later, so it is unloaded right away.
            this.octree.removeRequests(this, !skipRefCounting);

            // The retained / plan-held files are not rendered, so they are released at once.
            this._releaseRetained(skipRefCounting ? this.octree.cooldownTicks : 0);
            this._releasePlanHeld(0);
        }
        this._fileRequests.clear();
        this._chunkPlan = null;

        if (!skipRefCounting && this.octree && !this.octree.destroyed) {
            // Decrement ref counts for all files currently in use (loaded files)
            const filesToDecRef = this.getFileDecrements();
            for (const fileIndex of filesToDecRef) {
                this.octree.decRefCount(fileIndex, 0);
            }

            // Clean up environment if present
            if (this.environmentPlacement) {
                this.octree.decEnvironmentRefCount();
            }
        }

        this.pending.clear();
        this.prefetchPending.clear();
        this.filePlacements.length = 0;
        this._coalescedRuns.length = 0;

        // Clean up environment placement
        if (this.environmentPlacement) {
            this.activePlacements.delete(this.environmentPlacement);
            this.environmentPlacement = null;
        }

        // Remove device event listener
        this._deviceLostEvent?.off();
        this._deviceLostEvent = null;
    }

    /**
     * Installs or clears a direct per-group chunk draw plan (Ruling 3(b)). When active, the
     * instance bypasses {@link GSplatBudgetBalancer}, `CUT_FALLBACK`, `_retainRegion`, and
     * {@link GSplatAssetLoader} requests completely: each planned group draws its `targetLevel`
     * if resident, else its `floorLevel` (never finer than `targetLevel`) if resident, else
     * nothing until floor arrives, and releases dropped units immediately (cooldown 0) on the
     * first sorted world-state retire.
     *
     * @param {{ targetLevel: ArrayLike<number>, floorLevel?: ArrayLike<number>|null, form?: ArrayLike<number>|null, floorForm?: ArrayLike<number>|null }|null} plan - Per-group
     * plan arrays indexed by store group order, or `null` to clear the plan.
     */
    setChunkPlan(plan) {
        if (plan === null || plan === undefined) {
            if (this._chunkPlan === null) return;
            this._chunkPlan = null;
            if (this.octree && !this.octree.destroyed) {
                this._releasePlanHeld(0);
            }
            this.prefetchPending.clear();
            this._evictUnreferenced = true;
            this.needsLodUpdate = true;
            return;
        }

        // Release any legacy cut retainers once when entering plan-driven mode.
        if (this._chunkPlan === null && this._retainedCount > 0 && this.octree && !this.octree.destroyed) {
            this._releaseRetained(0);
        }

        this._chunkPlan = {
            targetLevel: plan.targetLevel,
            floorLevel: plan.floorLevel ?? null,
            form: plan.form ?? null,
            floorForm: plan.floorForm ?? null
        };
        this.needsLodUpdate = true;
    }

    /**
     * Sets a per-node visibility mask (`0` = excluded, non-zero = visible), or `null` to restore
     * full-octree streaming. Ancestor closure is enforced so any visible node keeps its ancestors
     * visible for coarse-to-fine fallback while excluded branches consume zero budget, zero
     * requests, zero work-buffer slots, and evict their unreferenced files promptly.
     *
     * @param {Uint8Array|null} mask - Per-node visibility mask or null.
     */
    setNodeVisibility(mask) {
        if (mask === null || mask === undefined) {
            if (this.nodeVisibility === null) return;
            this.nodeVisibility = null;
            this._visibleChildCount = null;
            this._visibleChildrenSplats = null;
            this.needsLodUpdate = true;
            return;
        }

        const octree = this.octree;
        const { parentIndex, childStart, childCount, nodeSplats } = octree;
        const count = octree.nodeCount;
        const next = new Uint8Array(count);
        const copyLen = Math.min(count, mask.length);
        for (let i = 0; i < copyLen; i++) {
            next[i] = mask[i] ? 1 : 0;
        }

        // Breadth-first order guarantees parents precede children: propagate visibility upward
        // and compute per-node visible child counts and splat sums in one reverse pass.
        const visChildCount = new Int32Array(count);
        const visChildrenSplats = new Float64Array(count);
        for (let n = count - 1; n >= 0; n--) {
            if (next[n]) {
                const parent = parentIndex[n];
                if (parent >= 0) {
                    next[parent] = 1;
                }
            }
            const first = childStart[n];
            const end = first + childCount[n];
            let vc = 0;
            let vs = 0;
            for (let c = first; c < end; c++) {
                if (next[c]) {
                    vc++;
                    vs += nodeSplats[c];
                }
            }
            visChildCount[n] = vc;
            visChildrenSplats[n] = vs;
        }

        // Skip redundant LOD re-evaluations when the normalized mask is unchanged.
        const prev = this.nodeVisibility;
        let changed = prev === null || prev.length !== count;
        let narrowed = prev === null;
        if (!changed && prev !== null) {
            for (let i = 0; i < count; i++) {
                if (prev[i] !== next[i]) {
                    changed = true;
                    if (prev[i] && !next[i]) narrowed = true;
                }
            }
        }
        if (!changed) return;

        this.nodeVisibility = next;
        this._visibleChildCount = visChildCount;
        this._visibleChildrenSplats = visChildrenSplats;
        this.needsLodUpdate = true;
        if (narrowed) {
            this._evictUnreferenced = true;
        }
    }

    /**
     * Whether node `n` has at least one visible direct child under the active visibility mask.
     *
     * @param {number} n - Node index.
     * @returns {boolean} True if node `n` can refine into visible children.
     */
    hasVisibleChildren(n) {
        return this._visibleChildCount ? this._visibleChildCount[n] > 0 : this.octree.childCount[n] > 0;
    }

    /**
     * Splat-count delta of refining node `n` into its visible children.
     *
     * @param {number} n - Node index.
     * @returns {number} Signed splat delta.
     */
    getRefineDelta(n) {
        const childrenSplats = this._visibleChildrenSplats ? this._visibleChildrenSplats[n] : this.octree.childrenSplats[n];
        return childrenSplats - this.octree.nodeSplats[n];
    }

    /**
     * Whether an immediate eviction of newly unreferenced files is pending.
     *
     * @returns {boolean} True when immediate eviction is pending.
     */
    hasImmediateEvict() {
        return this._evictUnreferenced;
    }

    /**
     * Consumes and returns the immediate-eviction flag.
     *
     * @returns {boolean} True when immediate eviction was requested.
     */
    consumeImmediateEvict() {
        const v = this._evictUnreferenced;
        this._evictUnreferenced = false;
        return v;
    }

    /**
     * Handles device lost event by releasing all loaded resources.
     *
     * @private
     */
    _onDeviceLost() {
        // Decrement ref counts for all currently loaded file resources
        this._releaseRetained(0);
        this._releasePlanHeld(0);
        for (let i = 0; i < this.filePlacements.length; i++) {
            if (this.filePlacements[i]) {
                // zero cooldown, immediate unload
                this.octree.decRefCount(i, 0);
            }
        }

        // Clear all internal state
        this.filePlacements.fill(null);
        this._coalescedRuns.fill(null);
        this.activePlacements.clear();
        this.pending.clear();
        this.removedCandidates.clear();
        this.prefetchPending.clear();

        // Reset all nodes to invisible
        this.nodeLod.fill(-1);
        this._drawnCount = 0;

        // Clean up environment if present
        if (this.environmentPlacement) {
            this.activePlacements.delete(this.environmentPlacement);
            this.environmentPlacement = null;
            this.octree.unloadEnvironmentResource();
        }

        // Mark that LOD needs to be re-evaluated after context restore
        this.dirtyModifiedPlacements = true;
        this.dirtyPlacementSetChanged = true;
        this.needsLodUpdate = true;
    }

    /**
     * Returns the file indices currently referenced by this instance that should be decremented
     * when the instance is destroyed.
     *
     * @returns {number[]} Array of file indices to decRef.
     */
    getFileDecrements() {
        const toRelease = [];
        for (let i = 0; i < this.filePlacements.length; i++) {
            if (this.filePlacements[i]) {
                toRelease.push(i);
            }
        }
        return toRelease;
    }

    /**
     * Requests the file of a node, and watches it so that the cut is chosen again once it loads.
     *
     * @param {number} nodeIndex - The node.
     * @param {number} tier - The load tier, one of the LOAD_TIER_* values.
     * @private
     */
    _requestCutNode(nodeIndex, tier) {
        const fileIndex = this.octree.nodeFile[nodeIndex];
        if (fileIndex === -1) return;

        Debug.call(() => {
            this._debugWaiting ??= new Int32Array(this.octree.nodeCount);
            this._debugWaiting[this._debugWaitingCount++] = nodeIndex;
        });

        const distanceRank = 1 / (1 + Math.max(this.nodeDistSq[nodeIndex], 1e-12));
        if (!this.requestFile(fileIndex, tier, distanceRank)) {
            this.prefetchPending.add(fileIndex);
        }
    }

    /**
     * Starts a cut through this instance's octree, chosen by GSplatBudgetBalancer#balance for the
     * current LOD update.
     *
     * @param {number} step - The size of a band on the allocator's scale axis.
     * @param {number} offset - This instance's offset on the scale axis.
     */
    beginTreeCut(step, offset) {
        if (!this.treeRefined) {
            const count = this.octree.nodeCount;
            this.treeRefined = new Uint32Array(count);
            this.treePosition = new Float64Array(count);
            this._treeLoadedStamp = new Uint32Array(count);
            this._treeLoaded = new Uint8Array(count);
            this._treeCoverStamp = new Uint32Array(count);
            this._treeCover = new Uint8Array(count);
            this._treeWithinStamp = new Uint32Array(count);
            this._treeWithin = new Uint8Array(count);
            this._treeStack = new Int32Array(count);
            this._treeStackState = new Uint8Array(count);
            this._drawn ??= new Int32Array(count);
            this._drawnNext ??= new Int32Array(count);
            this._drawStamp ??= new Uint32Array(count);

            const fileCount = this.octree.files.length;
            this._retained = new Int32Array(fileCount);
            this._retainedNext = new Int32Array(fileCount);
            this._retainStamp = new Uint32Array(fileCount);
            this._retainHeld = new Uint8Array(fileCount);
        }
        this.treeStamp++;
        this.treeStep = step;
        this.treeOffset = offset;
        this.treeCutStop = Infinity;
    }

    /**
     * Measures the raw squared world distance from the camera to node `n` (without parent clamp).
     *
     * @param {number} n - The node index.
     * @returns {number} Squared world distance with FOV/behind-camera scaling.
     * @private
     */
    _measureNodeDistanceSq(n) {
        const boundsFlat = this.octree.nodeBoundsMinMax;
        const { x: px, y: py, z: pz } = this._cameraPos;
        const b = n * 6;

        let qx = px;
        if (qx < boundsFlat[b]) qx = boundsFlat[b];
        else if (qx > boundsFlat[b + 3]) qx = boundsFlat[b + 3];

        let qy = py;
        if (qy < boundsFlat[b + 1]) qy = boundsFlat[b + 1];
        else if (qy > boundsFlat[b + 4]) qy = boundsFlat[b + 4];

        let qz = pz;
        if (qz < boundsFlat[b + 2]) qz = boundsFlat[b + 2];
        else if (qz > boundsFlat[b + 5]) qz = boundsFlat[b + 5];

        const dx = qx - px;
        const dy = qy - py;
        const dz = qz - pz;
        const distanceSq = dx * dx + dy * dy + dz * dz;

        let penaltyFactor = 1;
        if (this._penalty > 0 && distanceSq > 0.0001) {
            const fwd = this._cameraFwd;
            const dot = fwd.x * dx + fwd.y * dy + fwd.z * dz;
            if (dot < 0) {
                penaltyFactor = 1 + (-dot / Math.sqrt(distanceSq)) * this._penalty;
            }
        }

        return distanceSq * penaltyFactor * penaltyFactor * this._distanceScaleSq;
    }

    /**
     * Measures and records the squared world distance from the camera to one node, with the FOV
     * compensation and the behind-camera penalty folded in. It is the only way camera position
     * influences LOD selection, and what orders the loads of one LOD level. Distance is measured to
     * the nearest point of the node's bounds, the same way under both projections - an orthographic
     * footprint carries no depth term, so this is what gives it a distance ordering at all.
     *
     * A node is never nearer than its parent, which the cut measures first: the allocator relies on
     * a child never asking for more detail than its parent. Nested bounds give that on their own,
     * but the behind-camera penalty depends on direction, so it can raise a parent above its child.
     *
     * @param {number} n - The node.
     * @returns {number} The squared distance.
     */
    measureTreeNode(n) {
        let value = this._measureNodeDistanceSq(n);
        const parent = this.octree.parentIndex[n];
        if (parent >= 0 && value < this.nodeDistSq[parent]) {
            value = this.nodeDistSq[parent];
        }
        this.nodeDistSq[n] = value;
        return value;
    }

    /**
     * Whether a node reached by the current cut is loaded, or has no data to load. Polls the
     * loader, so a file that finished loading is seen.
     *
     * @param {number} n - The node.
     * @returns {boolean} True when the node can render.
     * @private
     */
    _isTreeNodeLoaded(n) {
        const stamp = this.treeStamp;
        const memo = /** @type {Uint8Array} */ (this._treeLoaded);
        const memoStamp = /** @type {Uint32Array} */ (this._treeLoadedStamp);
        if (memoStamp[n] !== stamp) {
            const octree = this.octree;
            const fileIndex = octree.nodeFile[n];
            memo[n] = fileIndex === -1 || octree.pollFileResource(fileIndex) ? 1 : 0;
            memoStamp[n] = stamp;
        }
        return memo[n] === 1;
    }

    /**
     * Whether a node's region can render from any loaded data right now - its own, or that of nodes
     * below it. Skips the subtrees with nothing loaded, see GSplatOctree#loadedBelow.
     *
     * @param {number} n - The node.
     * @returns {boolean} True when the region is coverable.
     * @private
     */
    _isTreeCoverable(n) {
        const stamp = this.treeStamp;
        const memo = /** @type {Uint8Array} */ (this._treeCover);
        const memoStamp = /** @type {Uint32Array} */ (this._treeCoverStamp);
        if (memoStamp[n] !== stamp) {
            const { childStart, childCount, loadedBelow } = this.octree;
            let coverable = this._isTreeNodeLoaded(n);
            if (!coverable && childCount[n] > 0 && loadedBelow[n] > 0) {
                const vis = this.nodeVisibility;
                let anyVisibleChild = false;
                coverable = true;
                for (let c = childStart[n], end = c + childCount[n]; c < end; c++) {
                    if (vis && !vis[c]) continue;
                    anyVisibleChild = true;
                    if (!this._isTreeCoverable(c)) {
                        coverable = false;
                        break;
                    }
                }
                if (!anyVisibleChild) coverable = false;
            }
            memo[n] = coverable ? 1 : 0;
            memoStamp[n] = stamp;
        }
        return memo[n] === 1;
    }

    /**
     * Whether a node's region can render from loaded data no finer than the current cut asks for,
     * and no more than `underfillLimit` levels coarser than its distance asks for. Only follows the
     * nodes the cut refines, which it has measured.
     *
     * @param {number} n - A node the cut reached.
     * @param {number} underfillLimit - See GSplatParams#lodUnderfillLimit.
     * @returns {boolean} True when the region is within the limit.
     * @private
     */
    _isTreeWithinLimit(n, underfillLimit) {
        const stamp = this.treeStamp;
        const memo = /** @type {Uint8Array} */ (this._treeWithin);
        const memoStamp = /** @type {Uint32Array} */ (this._treeWithinStamp);
        if (memoStamp[n] !== stamp) {
            const { childStart, childCount, nodeLevel } = this.octree;
            const refines = this.treeRefined[n] === stamp;
            let within = this._isTreeNodeLoaded(n) && (!refines || nodeLevel[n] - this._treeBand(n) <= underfillLimit);
            if (!within && refines) {
                const vis = this.nodeVisibility;
                let anyVisibleChild = false;
                within = true;
                for (let c = childStart[n], end = c + childCount[n]; c < end; c++) {
                    if (vis && !vis[c]) continue;
                    anyVisibleChild = true;
                    if (!this._isTreeWithinLimit(c, underfillLimit)) {
                        within = false;
                        break;
                    }
                }
                if (!anyVisibleChild) within = false;
            }
            memo[n] = within ? 1 : 0;
            memoStamp[n] = stamp;
        }
        return memo[n] === 1;
    }

    /**
     * The LOD band the current cut gives a node it measured: the level its distance asks for at the
     * scale the cut stopped at.
     *
     * @param {number} n - The node.
     * @returns {number} The band, an absolute LOD index within the range.
     * @private
     */
    _treeBand(n) {
        // the node whose switch point stopped the cut sits on a band boundary, which rounding must
        // not move to the finer side
        const span = this.rangeMax - this.rangeMin + 1;
        let band = Math.floor((this.treePosition[n] - this.treeCutStop) / this.treeStep + 1e-9);
        if (!(band >= 0)) band = 0;
        else if (band > span - 1) band = span - 1;
        return this.rangeMin + band;
    }

    /**
     * Renders the cut GSplatBudgetBalancer#balance chose, walking only the nodes it reached and the
     * loaded data below them it falls back on, and applies it to the nodes whose state it changes -
     * the cost follows the size of the cut, not of the octree.
     *
     * A node the allocator refines hands its region to its children, and the walk from the top
     * level down renders the first node on each path it does not refine. The nodes rendered this
     * way cover the scene exactly once.
     *
     * Only loaded data is ever rendered, so a change of the cut takes effect at once, in one world
     * state, with no frame showing a region twice or not at all. While the cut streams in, a region
     * whose nodes are not loaded renders other loaded data instead, preferring coarser data:
     * - A node coarser than asked for renders while the nodes it refines to load, when it is no more
     * than `underfillLimit` levels coarser than its distance asks for. So when the cut gets coarser,
     * a loaded ancestor of the nodes it moves to renders until they load, and the splat count stays
     * within the plan.
     * - Otherwise the finer loaded data below the region renders until the nodes it moves to load,
     * as when no coarser data within the limit is loaded, or the limit is 0.
     * - A node renders however much coarser than asked for when nothing finer is loaded, so the
     * view streams in coarse to fine one level at a time. Only the parts of the scene with nothing
     * loaded at all, as at the start, render nothing.
     *
     * @param {number} underfillLimit - See GSplatParams#lodUnderfillLimit.
     * @private
     */
    _applyTreeCut(underfillLimit) {
        const octree = this.octree;
        const { nodeCount, nodeFile, parentIndex, childStart, childCount, nodeLevel, loadedBelow } = octree;
        const stamp = this.treeStamp;
        const refined = /** @type {Uint32Array} */ (this.treeRefined);
        const stack = /** @type {Int32Array} */ (this._treeStack);
        const stackState = /** @type {Uint8Array} */ (this._treeStackState);
        const drawn = /** @type {Int32Array} */ (this._drawnNext);
        let drawnCount = 0;
        this._retainedNextCount = 0;

        Debug.call(() => {
            this._debugWaitingCount = 0;
        });

        // the top level nodes are stored first
        const vis = this.nodeVisibility;
        let top = 0;
        for (let n = 0; n < nodeCount && parentIndex[n] < 0; n++) {
            if (vis && !vis[n]) continue;
            stack[top] = n;
            stackState[top++] = CUT_ACTIVE;
        }

        while (top > 0) {
            const n = stack[--top];
            const nodeState = stackState[top];
            const first = childStart[n];
            const end = first + childCount[n];
            const loaded = this._isTreeNodeLoaded(n);

            // a region with no node loaded yet renders whatever is loaded below it, measured as the
            // allocator measures the nodes it reaches, for the distance others read off it
            if (nodeState === CUT_FALLBACK) {
                this.measureTreeNode(n);
                if (loaded) {
                    drawn[drawnCount++] = n;
                } else if (loadedBelow[n] > 0) {
                    for (let c = first; c < end; c++) {
                        if (vis && !vis[c]) continue;
                        stack[top] = c;
                        stackState[top++] = CUT_FALLBACK;
                    }
                }
                continue;
            }

            // a node the cut does not refine renders, or until it loads, the finer data below it
            if (refined[n] !== stamp) {
                if (loaded) {
                    drawn[drawnCount++] = n;
                } else {
                    this._requestCutNode(n, this._isTreeCoverable(n) ? LOAD_TIER_SWITCH : LOAD_TIER_VISIBLE);
                    if (loadedBelow[n] > 0) {
                        for (let c = first; c < end; c++) {
                            if (vis && !vis[c]) continue;
                            stack[top] = c;
                            stackState[top++] = CUT_FALLBACK;
                        }
                    }
                }
                continue;
            }

            let allCoverable = true;
            let allWithinLimit = true;
            let hasVisChild = false;
            for (let c = first; c < end; c++) {
                if (vis && !vis[c]) continue;
                hasVisChild = true;
                if (!this._isTreeCoverable(c)) allCoverable = false;
                if (!this._isTreeWithinLimit(c, underfillLimit)) allWithinLimit = false;
            }
            if (!hasVisChild) {
                allCoverable = false;
                allWithinLimit = false;
            }

            if (!allWithinLimit && loaded && (nodeLevel[n] - this._treeBand(n) <= underfillLimit || !allCoverable)) {
                // the node renders coarser than asked for while the children it refines to load, and
                // holds what of them is loaded already
                drawn[drawnCount++] = n;
                for (let c = first; c < end; c++) {
                    if (vis && !vis[c]) continue;
                    if (!this._isTreeWithinLimit(c, underfillLimit) && !this._isTreeNodeLoaded(c)) {
                        this._requestCutNode(c, LOAD_TIER_SWITCH);
                    }
                    this._retainRegion(c);
                }
            } else if (allWithinLimit || allCoverable) {
                // refine, each child region rendering by its own LOD, or from the finer data below
                // it where nothing within the limit is loaded
                for (let c = first; c < end; c++) {
                    if (vis && !vis[c]) continue;
                    stack[top] = c;
                    stackState[top++] = CUT_ACTIVE;
                }
            } else {
                // only a top level node gets here, with nothing to render in its place: what is
                // loaded below it renders until it loads
                this._requestCutNode(n, LOAD_TIER_VISIBLE);
                if (loadedBelow[n] > 0) {
                    for (let c = first; c < end; c++) {
                        if (vis && !vis[c]) continue;
                        stack[top] = c;
                        stackState[top++] = CUT_FALLBACK;
                    }
                }
            }
        }

        // Apply: the nodes the cut renders first, so a file whose ranges move between nodes keeps
        // its placement, then hide the nodes it no longer renders.
        const nodeLod = this.nodeLod;
        const drawStamp = /** @type {Uint32Array} */ (this._drawStamp);
        for (let i = 0; i < drawnCount; i++) {
            const n = drawn[i];
            drawStamp[n] = stamp;
            const level = nodeLevel[n];
            if (nodeLod[n] !== level) {
                const fileIndex = nodeFile[n];
                if (fileIndex !== -1) {
                    this.incrementFileRef(fileIndex, n, level);
                    if (this.filePlacements[fileIndex]?.resource) {
                        nodeLod[n] = level;
                    }
                }
            }
        }

        const previous = /** @type {Int32Array} */ (this._drawn);
        for (let i = 0; i < this._drawnCount; i++) {
            const n = previous[i];
            if (drawStamp[n] !== stamp && nodeLod[n] >= 0) {
                this.decrementFileRef(nodeFile[n], n);
                nodeLod[n] = -1;
            }
        }

        this._drawn = drawn;
        this._drawnNext = previous;
        this._drawnCount = drawnCount;

        // Hold the files this cut retains, and release those only the previous one did. They are not
        // rendered, so a release needs no world state to retire it first.
        const retained = /** @type {Int32Array} */ (this._retainedNext);
        const retainStamp = /** @type {Uint32Array} */ (this._retainStamp);
        const retainHeld = /** @type {Uint8Array} */ (this._retainHeld);
        for (let i = 0; i < this._retainedNextCount; i++) {
            const fileIndex = retained[i];
            if (!retainHeld[fileIndex]) {
                retainHeld[fileIndex] = 1;
                octree.incRefCount(fileIndex);
            }
        }

        const previousRetained = /** @type {Int32Array} */ (this._retained);
        const releaseCooldown = this._evictUnreferenced ? 0 : octree.cooldownTicks;
        for (let i = 0; i < this._retainedCount; i++) {
            const fileIndex = previousRetained[i];
            if (retainStamp[fileIndex] !== stamp) {
                retainHeld[fileIndex] = 0;
                octree.decRefCount(fileIndex, releaseCooldown);
            }
        }

        this._retained = retained;
        this._retainedNext = previousRetained;
        this._retainedCount = this._retainedNextCount;
    }

    /**
     * Retains the loaded data of a region a coarser node renders in place of until the rest of the
     * region loads: every loaded node the cut reaches in it. Once the rest loads, the cut can render
     * any of them - the nodes it refines to, or coarser ones in place of those still loading.
     *
     * @param {number} n - A node the cut reached.
     * @private
     */
    _retainRegion(n) {
        const { nodeFile, childStart, childCount } = this.octree;
        if (this._isTreeNodeLoaded(n)) {
            const fileIndex = nodeFile[n];
            const retainStamp = /** @type {Uint32Array} */ (this._retainStamp);
            if (fileIndex !== -1 && retainStamp[fileIndex] !== this.treeStamp) {
                retainStamp[fileIndex] = this.treeStamp;
                /** @type {Int32Array} */ (this._retainedNext)[this._retainedNextCount++] = fileIndex;
            }
        }
        if (this.treeRefined[n] === this.treeStamp) {
            const vis = this.nodeVisibility;
            for (let c = childStart[n], end = c + childCount[n]; c < end; c++) {
                if (vis && !vis[c]) continue;
                this._retainRegion(c);
            }
        }
    }

    /**
     * Releases the files the cut retains.
     *
     * @param {number} cooldownTicks - See GSplatOctree#decRefCount.
     * @private
     */
    _releaseRetained(cooldownTicks) {
        const retained = this._retained;
        const retainHeld = this._retainHeld;
        if (retained && retainHeld) {
            for (let i = 0; i < this._retainedCount; i++) {
                retainHeld[retained[i]] = 0;
                this.octree.decRefCount(retained[i], cooldownTicks);
            }
        }
        this._retainedCount = 0;
    }

    /**
     * Allocates the compact buffers used by {@link _applyChunkPlan}.
     *
     * @private
     */
    _ensurePlanBuffers() {
        if (!this._drawn) {
            const count = this.octree.nodeCount;
            this._drawn = new Int32Array(count);
            this._drawnNext = new Int32Array(count);
            this._drawStamp = new Uint32Array(count);
        }
        if (!this._planHeld) {
            const fileCount = this.octree.files.length;
            this._planHeld = new Int32Array(fileCount);
            this._planHeldNext = new Int32Array(fileCount);
            this._planHeldStamp = new Uint32Array(fileCount);
            this._planHeldFlag = new Uint8Array(fileCount);
        }
    }

    /**
     * Releases non-drawn floor units held by the active chunk plan.
     *
     * @param {number} cooldownTicks - See GSplatOctree#decRefCount.
     * @private
     */
    _releasePlanHeld(cooldownTicks) {
        const held = this._planHeld;
        const flag = this._planHeldFlag;
        if (held && flag) {
            for (let i = 0; i < this._planHeldCount; i++) {
                const fileIndex = held[i];
                flag[fileIndex] = 0;
                this.octree.decRefCount(fileIndex, cooldownTicks);
            }
        }
        this._planHeldCount = 0;
    }

    /**
     * Directly applies the active chunk draw plan (`{ targetLevel, floorLevel, form, floorForm }`),
     * bypassing {@link GSplatBudgetBalancer}, `CUT_FALLBACK`, `_retainRegion`, and
     * {@link GSplatAssetLoader}. Each planned group draws `targetLevel` if resident, else
     * `floorLevel` (never finer than `targetLevel`) if resident, else nothing until floor
     * arrives. Floor units stay held while `target` draws so coarsening opens zero holes and
     * floor form upgrades land cleanly (T7). Dropped units release with cooldown 0 on the first
     * sorted world-state retire.
     *
     * @private
     */
    _applyChunkPlan() {
        const plan = this._chunkPlan;
        if (!plan) return;

        this._ensurePlanBuffers();
        this.treeStamp++;
        const stamp = this.treeStamp;

        const octree = this.octree;
        const {
            lodLevels: levels,
            nodeCount,
            nodeFile,
            nodeLevel,
            fileResources,
            fileForm,
            fileLoadedForm,
            parentIndex
        } = octree;

        let groups = octree.groupCount;
        if (groups === 0 && levels > 0) {
            while (groups < nodeCount && parentIndex[groups] < 0) groups++;
        }

        const { targetLevel, floorLevel, form, floorForm } = plan;
        const groupLimit = Math.min(groups, targetLevel.length);
        const drawn = /** @type {Int32Array} */ (this._drawnNext);
        const drawStamp = /** @type {Uint32Array} */ (this._drawStamp);
        const planHeld = /** @type {Int32Array} */ (this._planHeldNext);
        const planHeldStamp = /** @type {Uint32Array} */ (this._planHeldStamp);
        const planHeldFlag = /** @type {Uint8Array} */ (this._planHeldFlag);
        const nodeLod = this.nodeLod;
        const fileCount = octree.files.length;

        let drawnCount = 0;
        let heldCount = 0;

        this.prefetchPending.clear();
        fileForm.fill(GSPLAT_FORM_NONE);

        Debug.call(() => {
            this._debugWaitingCount = 0;
        });

        for (let g = 0; g < groupLimit; g++) {
            const target = targetLevel[g];
            const reqForm = form ? form[g] : GSPLAT_FORM_FULL;
            const reqFloorForm = floorForm ? floorForm[g] : reqForm;
            if (target < 0 || target >= levels || reqForm <= GSPLAT_FORM_NONE) {
                continue;
            }

            let floor = floorLevel ? floorLevel[g] : (levels - 1);
            if (floor >= 0) {
                // Ruling 8(a) / Decision (d): floor is never finer than targetLevel.
                if (floor < target) floor = target;
                if (floor >= levels) floor = levels - 1;
            }

            const targetNode = (levels - 1 - target) * groups + g;
            const targetFile = targetNode >= 0 && targetNode < nodeCount ? nodeFile[targetNode] : -1;
            const floorNode = floor >= 0 ? (levels - 1 - floor) * groups + g : -1;
            const floorFile = floorNode >= 0 && floorNode < nodeCount ? nodeFile[floorNode] : -1;

            // Record maximum requested form on both target and floor units (fixes T7 structurally);
            // a floor clamped onto its target shares the file, so the max keeps the target's form.
            if (targetFile >= 0 && reqForm > fileForm[targetFile]) {
                fileForm[targetFile] = reqForm;
            }
            if (floorFile >= 0 && reqFloorForm > fileForm[floorFile]) {
                fileForm[floorFile] = reqFloorForm;
            }

            const targetReady = targetFile >= 0 && fileResources.has(targetFile);
            const floorReady = floorFile >= 0 && fileResources.has(floorFile);

            if (targetFile >= 0 && (!targetReady || fileLoadedForm[targetFile] < reqForm)) {
                this.prefetchPending.add(targetFile);
            }
            if (floorFile >= 0 && reqFloorForm > GSPLAT_FORM_NONE && (!floorReady || fileLoadedForm[floorFile] < reqFloorForm)) {
                this.prefetchPending.add(floorFile);
            }

            if (targetReady) {
                drawn[drawnCount++] = targetNode;
                // Keep floor resident (non-drawn) while target draws so coarsening opens 0 holes.
                if (floorReady && floorFile !== targetFile && planHeldStamp[floorFile] !== stamp) {
                    planHeldStamp[floorFile] = stamp;
                    planHeld[heldCount++] = floorFile;
                }
            } else if (floorNode >= 0 && floorNode !== targetNode && floorReady) {
                drawn[drawnCount++] = floorNode;
            } else {
                Debug.call(() => {
                    this._debugWaiting ??= new Int32Array(nodeCount);
                    if (floorNode >= 0) this._debugWaiting[this._debugWaitingCount++] = floorNode;
                });
            }
        }

        // Phase 1: apply newly drawn nodes and swap placements whose unit upgraded form in place,
        // each drawn file's distance becoming its nearest drawn node's.
        const nodeDistSq = this.nodeDistSq;
        for (let i = 0; i < drawnCount; i++) {
            const fileIndex = nodeFile[drawn[i]];
            if (fileIndex !== -1) nodeDistSq[nodeCount + fileIndex] = Infinity;
        }
        for (let i = 0; i < drawnCount; i++) {
            const n = drawn[i];
            drawStamp[n] = stamp;
            const level = nodeLevel[n];
            const fileIndex = nodeFile[n];
            const distSq = this._measureNodeDistanceSq(n);
            nodeDistSq[n] = distSq;
            if (fileIndex !== -1) {
                nodeDistSq[nodeCount + fileIndex] = Math.min(nodeDistSq[nodeCount + fileIndex], distSq);
                if (nodeLod[n] !== level) {
                    this.incrementFileRef(fileIndex, n, level);
                    if (this.filePlacements[fileIndex]?.resource) {
                        nodeLod[n] = level;
                    }
                }
                const placement = this.filePlacements[fileIndex];
                const res = octree.getFileResource(fileIndex);
                if (placement && res) {
                    if (placement.resource !== res) {
                        this.addFilePlacement(fileIndex);
                    }
                    const loaded = fileLoadedForm[fileIndex] || GSPLAT_FORM_FULL;
                    const desiredRenderForm = Math.min(loaded, fileForm[fileIndex]);
                    if ('renderForm' in res && res.renderForm !== desiredRenderForm) {
                        res.renderForm = desiredRenderForm;
                        for (const nodeIndex of placement.intervals.keys()) {
                            this.nodeAllocId[nodeIndex] = GsplatAllocId.get();
                        }
                        this._coalescedRuns[fileIndex] = null;
                        this.dirtyModifiedPlacements = true;
                    }
                }
            }
        }

        // Phase 2: retain non-drawn floor units BEFORE releasing previous drawn nodes so a floor
        // transitioning from drawn -> non-drawn never transiently drops to refcount 0.
        for (let i = 0; i < heldCount; i++) {
            const fileIndex = planHeld[i];
            if (!planHeldFlag[fileIndex]) {
                planHeldFlag[fileIndex] = 1;
                octree.incRefCount(fileIndex);
            }
        }

        // Phase 3: hide previously drawn nodes no longer drawn in this plan.
        let droppedAny = false;
        const previous = /** @type {Int32Array} */ (this._drawn);
        for (let i = 0; i < this._drawnCount; i++) {
            const n = previous[i];
            if (drawStamp[n] !== stamp && nodeLod[n] >= 0) {
                this.decrementFileRef(nodeFile[n], n);
                nodeLod[n] = -1;
                droppedAny = true;
            }
        }

        this._drawn = drawn;
        this._drawnNext = previous;
        this._drawnCount = drawnCount;

        // Phase 4: release non-drawn floor units no longer held (not rendered -> cooldown 0 now).
        const previousHeld = /** @type {Int32Array} */ (this._planHeld);
        for (let i = 0; i < this._planHeldCount; i++) {
            const fileIndex = previousHeld[i];
            if (planHeldStamp[fileIndex] !== stamp) {
                planHeldFlag[fileIndex] = 0;
                octree.decRefCount(fileIndex, 0);
                droppedAny = true;
            }
        }

        this._planHeld = planHeld;
        this._planHeldNext = previousHeld;
        this._planHeldCount = heldCount;

        // Also evict any resident unit whose refcount is already 0 (e.g. arrived after plan dropped).
        if (!droppedAny && fileResources.size > 0) {
            for (const fileIndex of fileResources.keys()) {
                if (fileIndex < fileCount && octree.fileRefCounts[fileIndex] === 0) {
                    droppedAny = true;
                    break;
                }
            }
        }
        if (droppedAny) {
            this._evictUnreferenced = true;
        }
    }

    /**
     * Requests a file for this LOD update, unless it is already loaded. A file requested more than
     * once keeps its highest priority.
     *
     * The priority is ranked by tier first. Within a tier, coarser LOD levels load first, so the
     * whole view refines one level at a time instead of the nearest nodes refining all the way
     * before farther ones get their first step. Within a level, nearer loads first.
     *
     * @param {number} fileIndex - The file index.
     * @param {number} tier - The load tier, one of the LOAD_TIER_* values.
     * @param {number} distanceRank - The requesting node's distance mapped monotonically into
     * [0, 1), higher is nearer.
     * @returns {boolean} True if the file is already loaded.
     */
    requestFile(fileIndex, tier, distanceRank) {
        if (this.octree.pollFileResource(fileIndex)) {
            return true;
        }

        const octree = this.octree;
        const priority = tier + (octree.files[fileIndex].lodLevel + distanceRank) / octree.lodLevels;

        const current = this._fileRequests.get(fileIndex);
        if (current === undefined || priority > current) {
            this._fileRequests.set(fileIndex, priority);
        }
        return false;
    }

    /**
     * Resolves the configured LOD range against the octree. Called before the budget allocator, so
     * it sees the current range.
     */
    resolveLodRange() {
        const maxLod = this.octree.lodLevels - 1;
        const { lodRangeMin, lodRangeMax } = this.placement;
        const rangeMin = Math.max(0, Math.min(lodRangeMin ?? 0, maxLod));
        const rangeMax = Math.max(rangeMin, Math.min(lodRangeMax ?? maxLod, maxLod));
        this.rangeMin = rangeMin;
        this.rangeMax = rangeMax;
    }

    /**
     * Prepares the camera terms of a LOD update: the camera position and forward in octree local
     * space, everything that scales a node's distance squared, and the behind-camera penalty. The
     * cut uses them to measure only the nodes it reaches, see
     * {@link GSplatOctreeInstance#measureTreeNode}.
     *
     * @param {GraphNode} cameraNode - The camera node.
     * @param {import('./gsplat-params.js').GSplatParams} params - Global gsplat parameters.
     */
    prepareDistances(cameraNode, params) {
        const { lodBehindPenalty } = params;

        // Uniform scale of the octree transform, for world-space distance conversion.
        const uniformScale = this.placement.node.getWorldTransform().getScale().x;

        const camera = cameraNode.camera;
        const ortho = camera.projection === PROJECTION_ORTHOGRAPHIC;

        // FOV compensation, perspective only: use min(tanHalfV, tanHalfH) to handle ultra-wide and
        // portrait.
        let fovScale = 1;
        if (!ortho) {
            // a backbuffer with no size in either dimension (e.g. a hidden canvas) reports a 0, NaN
            // or infinite aspect ratio, which would turn every distance, and so every LOD choice and
            // load priority, into NaN
            const cameraAspect = camera.aspectRatio;
            const aspectRatio = cameraAspect > 0 && Number.isFinite(cameraAspect) ? cameraAspect : 1;
            let tanHalfVFov = Math.tan(camera.fov * 0.5 * math.DEG_TO_RAD);
            if (camera.horizontalFov) {
                tanHalfVFov /= aspectRatio;
            }
            const tanHalfHFov = tanHalfVFov * aspectRatio;
            fovScale = Math.min(tanHalfVFov, tanHalfHFov) / REF_TAN_HALF_FOV;
        }

        // transform the camera position and forward to octree local space
        _invWorldMat.copy(this.placement.node.getWorldTransform()).invert();
        _invWorldMat.transformPoint(cameraNode.getPosition(), this._cameraPos);
        _invWorldMat.transformVector(cameraNode.forward, this._cameraFwd).normalize();

        // Everything that scales the distance, squared once. Node bounds are octree-local, so the
        // placement's uniform scale converts to world units.
        this._distanceScaleSq = (fovScale * uniformScale) * (fovScale * uniformScale);
        this._penalty = lodBehindPenalty > 1 ? lodBehindPenalty - 1 : 0;
    }

    /**
     * Applies the cut the budget allocator chose, see {@link GSplatOctreeInstance#_applyTreeCut},
     * and manages file placements. This is Pass 2 of the LOD update process.
     *
     * Also requests every file this instance waits for, with a load priority. The priority is
     * ranked by tier first - a region that shows nothing yet, then a node waiting for the nodes it
     * switches to - and within a tier by LOD level, coarsest first, and then by the node's
     * {@link GSplatOctreeInstance#nodeDistSq}. So the view fills with coarse data first and then refines one
     * level at a time across the whole view, each level nearest the camera first. A file shared by
     * several nodes takes the highest priority of them. The requests are submitted to the octree,
     * which combines them with those of its other instances and issues them in
     * {@link GSplatOctree#flushRequests}.
     *
     * @param {import('./gsplat-params.js').GSplatParams} params - Global gsplat parameters.
     */
    applyLodChanges(params) {
        if (this._chunkPlan !== null) {
            this._applyChunkPlan();
            return;
        }

        // rebuilt below from what the nodes still want, so a file nothing wants any more stops
        // being requested and tracked
        this.prefetchPending.clear();
        this._fileRequests.clear();

        this._applyTreeCut(params.lodUnderfillLimit ?? 0);

        // Every placement still waiting for its file must stay requested, or flushRequests would
        // withdraw it. The cut covers these with their own priorities, this is only a floor.
        for (const fileIndex of this.pending) {
            this.requestFile(fileIndex, LOAD_TIER_PREFETCH, 0);
        }

        this.octree.submitRequests(this, this._fileRequests);
    }

    /**
     * Increments reference count for a file and creates placement immediately.
     *
     * @param {number} fileIndex - The file index.
     * @param {number} nodeIndex - The octree node index.
     * @param {number} lodIndex - The LOD index for this node.
     */
    incrementFileRef(fileIndex, nodeIndex, lodIndex) {

        if (fileIndex === -1) return;

        // check if this is the first reference
        let placement = this.filePlacements[fileIndex];
        if (!placement) {

            // create placement (with null resource initially)
            placement = new GSplatPlacement(null, this.placement.node, lodIndex, null, this.placement);
            placement.fileIndex = fileIndex;
            this.filePlacements[fileIndex] = placement;

            // If we scheduled a remove for this file in this update, cancel it
            const removeScheduled = this.removedCandidates.delete(fileIndex);
            if (!removeScheduled) {
                this.octree.incRefCount(fileIndex);
            }

            // if resource is already loaded, allow it to be used
            if (!this.addFilePlacement(fileIndex)) {

                // resource not loaded yet, add to pending - applyLodChanges requests the load
                this.pending.add(fileIndex);
            }
        }

        // Add interval for this node to the placement
        const offset = this.octree.nodeOffset[nodeIndex];

        // Create interval as Vec2(start, end)
        const interval = new Vec2(offset, offset + this.octree.nodeSplats[nodeIndex] - 1);
        placement.intervals.set(nodeIndex, interval);
        this._coalescedRuns[fileIndex] = null;

        this.dirtyModifiedPlacements = true;
    }

    /**
     * Decrements reference count for a file and removes placement if needed.
     *
     * @param {number} fileIndex - The file index.
     * @param {number} nodeIndex - The octree node index.
     */
    decrementFileRef(fileIndex, nodeIndex) {

        if (fileIndex === -1) return;

        const placement = this.filePlacements[fileIndex];
        if (!placement) {
            return;
        }

        if (placement) {

            // remove interval for this node from the placement
            placement.intervals.delete(nodeIndex);
            this._coalescedRuns[fileIndex] = null;
            this.dirtyModifiedPlacements = true;

            // if this was the last reference, remove placement
            if (placement.intervals.size === 0) {
                // Only remove if it was added (has resource)
                if (placement.resource) {
                    this.activePlacements.delete(placement);

                    // Only signal a placement set change when the last child is removed,
                    // since that removes the bounds group and may shift boundsBaseIndex
                    // for other groups. Earlier removals leave the group intact.
                    if (this.activePlacements.size === 0) {
                        this.dirtyPlacementSetChanged = true;
                    }
                }

                // schedule a single decRef via world state
                this.removedCandidates.add(fileIndex);
                this.filePlacements[fileIndex] = null;
                this.pending.delete(fileIndex);
            }
        }
    }

    /**
     * A file's drawn intervals with nodes whose splats are contiguous in the file merged into one
     * half-open interval each, cached until the file's intervals, resource or render form change.
     * The drawn nodes come in plan order, so they are sorted by offset first. A merged interval
     * keeps its first node's allocation id, as the same first node and length always cover the
     * same splats, and is culled by the file's bounds (index `nodeCount + fileIndex`), whose
     * {@link GSplatOctreeInstance#nodeDistSq} entry also paces its SH colour refresh.
     *
     * @param {number} fileIndex - The file index.
     * @param {Map<number, Vec2>} intervals - The file placement's intervals, by node index.
     * @returns {{ intervals: number[], allocIds: number[], nodeIndices: number[], boundsIndices: number[], totalSplats: number }}
     * The merged intervals, as pairs, with per interval its allocation id, first node and bounds
     * index, and the count of splats they cover. Shared: read only.
     */
    getCoalescedIntervals(fileIndex, intervals) {
        let runs = this._coalescedRuns[fileIndex];
        if (runs) return runs;

        const { nodeCount, nodeOffset, nodeSplats } = this.octree;
        const n = intervals.size;
        if (_runKeys.length < n) {
            _runKeys = new Float64Array(Math.max(n, _runKeys.length * 2));
        }
        let k = 0;
        for (const nodeIndex of intervals.keys()) {
            _runKeys[k++] = nodeOffset[nodeIndex] * nodeCount + nodeIndex;
        }
        const keys = _runKeys.subarray(0, n).sort();

        runs = { intervals: [], allocIds: [], nodeIndices: [], boundsIndices: [], totalSplats: 0 };
        for (let i = 0; i < n;) {
            const firstNode = keys[i] % nodeCount;
            const start = (keys[i] - firstNode) / nodeCount;
            let end = start + nodeSplats[firstNode];
            let runNodes = 1;
            for (i++; i < n; i++, runNodes++) {
                const node = keys[i] % nodeCount;
                if ((keys[i] - node) / nodeCount !== end) break;
                end += nodeSplats[node];
            }
            runs.intervals.push(start, end);
            runs.allocIds.push(this.nodeAllocId[firstNode]);
            runs.nodeIndices.push(firstNode);
            runs.boundsIndices.push(runNodes === 1 ? firstNode : nodeCount + fileIndex);
            runs.totalSplats += end - start;
        }

        this._coalescedRuns[fileIndex] = runs;
        return runs;
    }

    /**
     * Gives a file's placement the file's loaded resource (including replacing the previous
     * resource when a unit upgrades form in place), and adds it to the active placement set.
     *
     * @param {number} fileIndex - The file index.
     * @returns {boolean} True if the placement has a resource to render from.
     */
    addFilePlacement(fileIndex) {
        const res = this.octree.getFileResource(fileIndex);
        const placement = this.filePlacements[fileIndex];
        if (!res || !placement) {
            return false;
        }

        if (placement.resource !== res) {
            // A unit that changed form re-uploads only its own blocks from the new resource.
            if (placement.resource) {
                for (const nodeIndex of placement.intervals.keys()) {
                    this.nodeAllocId[nodeIndex] = GsplatAllocId.get();
                }
                this._coalescedRuns[fileIndex] = null;
            }
            placement.resource = res;

            // Only signal a placement set change when the first child is added,
            // since that creates a new bounds group and may shift boundsBaseIndex
            // for other groups. Subsequent children join the existing group and
            // don't affect bounds structure.
            if (this.activePlacements.size === 0) {
                this.dirtyPlacementSetChanged = true;
            }

            this.activePlacements.add(placement);
            this.dirtyModifiedPlacements = true;
            // clear pending removal if we are reusing the file
            this.removedCandidates.delete(fileIndex);
        }
        return true;
    }

    /**
     * Tests if the octree instance has moved by more than the provided LOD update distance.
     *
     * @param {number} threshold - Distance threshold to trigger an update.
     * @returns {boolean} True if the octree instance has moved by more than the threshold, false otherwise.
     */
    testMoved(threshold) {
        const position = this.placement.node.getPosition();
        const length = position.distance(this.previousPosition);
        if (length > threshold) {
            return true;
        }
        return false;
    }

    /**
     * Updates the previous position of the octree instance.
     */
    updateMoved() {
        this.previousPosition.copy(this.placement.node.getPosition());
    }

    /**
     * Whether this instance asks for an update: loads ended since it last took them up, or its LOD
     * is asked again.
     *
     * @returns {boolean} True if the instance wants an update.
     */
    wantsUpdate() {
        return this.needsLodUpdate || this.placement.lodDirty ||
            (this.octree.assetLoader?.settledCount ?? 0) !== this._settledSeen ||
            this.octree.resourceVersion !== this._resourceVersionSeen;
    }

    /**
     * Updates the octree instance each frame.
     *
     * @returns {boolean} True if octree instance is dirty, false otherwise.
     */
    update() {

        // every load ended by now is taken up below
        this._settledSeen = this.octree.assetLoader?.settledCount ?? 0;

        // Direct unit arrivals / form upgrades / releases on plan-driven stores coalesce once per frame.
        if (this.octree.resourceVersion !== this._resourceVersionSeen) {
            this._resourceVersionSeen = this.octree.resourceVersion;
            this.needsLodUpdate = true;
        }

        // Re-evaluate LODs when the LOD range changed on the component
        if (this.placement.lodDirty) {
            this.placement.lodDirty = false;
            this.needsLodUpdate = true;
        }

        // Plan-driven stores consume ready unit resources directly; never poll GSplatAssetLoader.
        if (this._chunkPlan === null) {
            // handle pending loads
            if (this.pending.size) {
                for (const fileIndex of this.pending) {

                    // check if the asset has finished loading and store it if so
                    this.octree.ensureFileResource(fileIndex);

                    // if the resource became available, its placement can render
                    if (this.addFilePlacement(fileIndex)) {
                        _tempCompletedUrls.push(fileIndex);
                    }
                }

                // mark LOD update if any resource completed
                if (_tempCompletedUrls.length > 0) {
                    this.needsLodUpdate = true;
                }

                // remove completed items from pending
                for (const fileIndex of _tempCompletedUrls) {
                    this.pending.delete(fileIndex);
                }

                // clear temp array
                _tempCompletedUrls.length = 0;
            }

            // watch prefetched loads for completion to allow promotion
            this.pollPrefetchCompletions();
        }

        // handle environment loading
        if (this.octree.environmentUrl && !this.environmentPlacement) {
            // poll for environment resource completion
            this.octree.ensureEnvironmentResource();
            const envResource = this.octree.environmentResource;

            if (envResource) {
                // create environment placement with the loaded resource
                this.environmentPlacement = new GSplatPlacement(envResource, this.placement.node, 0, null, this.placement);
                this.environmentPlacement.aabb.copy(envResource.aabb);
                this.activePlacements.add(this.environmentPlacement);
                this.dirtyModifiedPlacements = true;
                this.dirtyPlacementSetChanged = true;

                // Now that the placement exists, _onDeviceLost will tear down this resource,
                // so its CPU-side ImageBitmap sources are no longer needed for re-upload.
                envResource.releaseTextureSources?.();
            }
        }

        // check if any placements need LOD update
        return this.consumeModifiedPlacements();
    }

    /**
     * Consumes and returns whether any placement changed (its intervals or its file) since last call.
     *
     * @returns {boolean} True if placements were modified since last call.
     */
    consumeModifiedPlacements() {
        const dirty = this.dirtyModifiedPlacements;
        this.dirtyModifiedPlacements = false;
        return dirty;
    }

    /**
     * Consumes and returns whether the active placement set membership changed (add/remove).
     *
     * @returns {boolean} True if placements were added or removed since last call.
     */
    consumePlacementSetChanged() {
        const changed = this.dirtyPlacementSetChanged;
        this.dirtyPlacementSetChanged = false;
        return changed;
    }

    // debug render world space bounds of the octree nodes the current LOD cut renders, colorized
    // by their LOD, and in gray the nodes it waits for, whose region renders other loaded data
    debugRender(scene) {
        Debug.call(() => {
            if (scene.gsplat.debug === GSPLAT_DEBUG_NODE_AABBS) {
                const modelMat = this.placement.node.getWorldTransform();
                const { nodeFile, nodeLevel, nodeBoundsMinMax: bf } = this.octree;
                const lodColors = getLodDebugColors();
                const drawBox = (n, color) => {
                    _tempDebugMin.set(bf[n * 6], bf[n * 6 + 1], bf[n * 6 + 2]);
                    _tempDebugMax.set(bf[n * 6 + 3], bf[n * 6 + 4], bf[n * 6 + 5]);
                    _tempDebugNodeAabb.setMinMax(_tempDebugMin, _tempDebugMax);
                    _tempDebugAabb.setFromTransformedAabb(_tempDebugNodeAabb, modelMat);
                    scene.immediate.drawWireAlignedBox(_tempDebugAabb.getMin(), _tempDebugAabb.getMax(), color, true, scene.defaultDrawLayer);
                };

                const drawn = /** @type {Int32Array} */ (this._drawn);
                for (let i = 0; i < this._drawnCount; i++) {
                    const n = drawn[i];
                    const level = nodeLevel[n];
                    if (nodeFile[n] !== -1) {
                        drawBox(n, lodColors[lodDebugColorIndex(level)]);
                    }
                }

                const waiting = /** @type {Int32Array} */ (this._debugWaiting);
                for (let i = 0; i < this._debugWaitingCount; i++) {
                    drawBox(waiting[i], _debugWaitingColor);
                }
            }
        });
    }

    /**
     * Returns true if this instance requests LOD re-evaluation and resets the flag.
     *
     * @returns {boolean} True if LOD should be re-evaluated.
     */
    consumeNeedsLodUpdate() {
        const v = this.needsLodUpdate;
        this.needsLodUpdate = false;
        return v;
    }

    /**
     * Polls prefetched file indices for completion and updates state.
     */
    pollPrefetchCompletions() {

        if (this.prefetchPending.size) {

            // poll loader and store resource in octree if ready
            for (const fileIndex of this.prefetchPending) {
                this.octree.ensureFileResource(fileIndex);
                if (this.octree.getFileResource(fileIndex)) {
                    _tempCompletedUrls.push(fileIndex);
                }
            }

            // remove completed from prefetchPending
            if (_tempCompletedUrls.length > 0) {
                this.needsLodUpdate = true;
            }

            for (const fileIndex of _tempCompletedUrls) {
                this.prefetchPending.delete(fileIndex);
            }
            _tempCompletedUrls.length = 0;
        }
    }
}

export { GSplatOctreeInstance };
