import { existsSync, readFileSync } from 'node:fs';

import { expect } from 'chai';

import { GSplatChunkStoreParser, readChunkStore } from '../../../src/framework/parsers/gsplat-chunk-store.js';
import { PIXELFORMAT_RGBA8 } from '../../../src/platform/graphics/constants.js';
import { NullGraphicsDevice } from '../../../src/platform/graphics/null/null-graphics-device.js';
import { Texture } from '../../../src/platform/graphics/texture.js';
import { PROJECTION_PERSPECTIVE } from '../../../src/scene/constants.js';
import { GraphNode } from '../../../src/scene/graph-node.js';
import { GSplatResourceCleanup } from '../../../src/scene/gsplat/gsplat-resource-cleanup.js';
import {
    GSPLAT_FORM_FULL,
    GSPLAT_FORM_NO_SH,
    GSPLAT_FORM_NONE,
    GSPLAT_FORM_POINTS,
    GSPLAT_FORM_POINTS_COLOR
} from '../../../src/scene/gsplat-unified/constants.js';
import { GSplatBudgetBalancer } from '../../../src/scene/gsplat-unified/gsplat-budget-balancer.js';
import { GSplatInfo } from '../../../src/scene/gsplat-unified/gsplat-info.js';
import { buildGSplatIntervalData } from '../../../src/scene/gsplat-unified/gsplat-interval-data.js';
import { GSplatOctreeInstance } from '../../../src/scene/gsplat-unified/gsplat-octree-instance.js';
import { GSplatOctree } from '../../../src/scene/gsplat-unified/gsplat-octree.js';
import { GSplatOctreeResource } from '../../../src/scene/gsplat-unified/gsplat-octree.resource.js';
import { GSplatParams } from '../../../src/scene/gsplat-unified/gsplat-params.js';
import { GSplatPlacement } from '../../../src/scene/gsplat-unified/gsplat-placement.js';
import {
    GSplatTexturePool,
    createChunkStoreUnitResource,
    inferUnitPartsForm
} from '../../../src/scene/gsplat-unified/gsplat-unit-resource.js';
import { GSplatWorkBuffer } from '../../../src/scene/gsplat-unified/gsplat-work-buffer.js';
import { GSplatWorld } from '../../../src/scene/gsplat-unified/gsplat-world.js';

const WFCN_MAGIC = 0x4e434657;

// Builds a synthetic WFCN v2 index.bin + tables.bin pair.
const buildSyntheticStore = ({ components = 7, groupsSpec, unitsSpec }) => {
    const levels = groupsSpec[0].levels.length;
    const groups = groupsSpec.length;
    const units = unitsSpec.length;

    const groupBytes = 32 + 12 * levels;
    const unitBytes = 36 + 4 * components;
    const indexBuf = new ArrayBuffer(24 + groups * groupBytes + units * unitBytes);
    const iv = new DataView(indexBuf);
    iv.setUint32(0, WFCN_MAGIC, true);
    iv.setUint32(4, 2, true);
    iv.setUint32(8, levels, true);
    iv.setUint32(12, groups, true);
    iv.setUint32(16, units, true);
    iv.setUint32(20, components, true);

    let o = 24;
    for (const g of groupsSpec) {
        iv.setUint32(o, g.id, true);
        iv.setInt32(o + 4, g.chunk, true);
        o += 8;
        for (let k = 0; k < 6; k++, o += 4) iv.setFloat32(o, g.bounds[k], true);
        for (let l = 0; l < levels; l++) {
            const [unit, offset, count] = g.levels[l];
            iv.setUint32(o, unit, true);
            iv.setUint32(o + 4, offset, true);
            iv.setUint32(o + 8, count, true);
            o += 12;
        }
    }

    for (const u of unitsSpec) {
        iv.setUint32(o, u.level, true);
        iv.setUint32(o + 4, u.tableSet ?? 0, true);
        iv.setUint32(o + 8, u.rows, true);
        o += 12;
        const means = u.means ?? [-1, -1, -1, 1, 1, 1];
        for (let k = 0; k < 6; k++, o += 4) iv.setFloat32(o, means[k], true);
        for (let c = 0; c < components; c++, o += 4) {
            iv.setUint32(o, u.lengths?.[c] ?? (16 + c), true);
        }
    }

    const tablesBuf = new ArrayBuffer(4 + (3 * 256 * 4 + 8));
    const tv = new DataView(tablesBuf);
    tv.setUint32(0, 1, true);
    let to = 4;
    for (let cb = 0; cb < 3; cb++) {
        for (let i = 0; i < 256; i++, to += 4) {
            tv.setFloat32(to, (i - 128) * 0.01 * (cb + 1), true);
        }
    }
    tv.setUint32(to, 65536, true);
    tv.setUint32(to + 4, 4096, true);

    return { indexBuf, tablesBuf };
};

const makeRgbaTex = (device, width = 4, height = 4, name = 'unitTex') => new Texture(device, {
    name,
    width,
    height,
    format: PIXELFORMAT_RGBA8,
    mipmaps: false
});

const makeCamera = () => {
    const cam = new GraphNode('cam');
    cam.camera = {
        projection: PROJECTION_PERSPECTIVE,
        fov: 45,
        horizontalFov: false,
        aspectRatio: 1,
        orthoHeight: 5
    };
    return cam;
};

describe('GSplat chunk-store (WFCN, c1, c4, Ruling 3(b))', function () {
    let device;

    beforeEach(function () {
        device = new NullGraphicsDevice({ width: 64, height: 64 });
    });

    afterEach(function () {
        device.destroy();
    });

    describe('WFCN binary index.bin (v2) and tables.bin', function () {
        it('parses WFCN v2 with 6 components and with 7 (identity) identically into flat octree arrays', function () {
            const groupsSpec = [
                { id: 10, chunk: 10, bounds: [0, 0, 0, 1, 1, 1], levels: [[2, 0, 100], [1, 0, 40], [0, 0, 10]] },
                { id: 100000, chunk: -1, bounds: [1, 0, 0, 2, 1, 1], levels: [[3, 0, 80], [1, 40, 30], [0, 10, 8]] }
            ];
            const unitsSpec = [
                { level: 2, rows: 18 },
                { level: 1, rows: 70 },
                { level: 0, rows: 100 },
                { level: 0, rows: 80 }
            ];

            for (const components of [6, 7]) {
                const { indexBuf, tablesBuf } = buildSyntheticStore({ components, groupsSpec, unitsSpec });
                const parsed = readChunkStore(indexBuf, tablesBuf);

                expect(parsed.store.version).to.equal(2);
                expect(parsed.store.components).to.equal(components);
                expect(parsed.store.levels).to.equal(3);
                expect(parsed.store.groups).to.equal(2);
                expect(parsed.store.units).to.equal(4);
                expect(Array.from(parsed.data.groups.id)).to.deep.equal([10, 100000]);
                expect(Array.from(parsed.data.groups.chunk)).to.deep.equal([10, -1]);

                const resource = new GSplatOctreeResource('/store/index.bin', parsed.data, null);
                const { octree } = resource;
                expect(octree.nodeCount).to.equal(6);
                expect(octree.groupCount).to.equal(2);
                expect(octree.assetLoader).to.equal(null);
                // Breadth-first coarsest-first layout: [L2 g0, L2 g1, L1 g0, L1 g1, L0 g0, L0 g1]
                expect(Array.from(octree.nodeLevel)).to.deep.equal([2, 2, 1, 1, 0, 0]);
                expect(Array.from(octree.nodeFile)).to.deep.equal([0, 0, 1, 1, 2, 3]);
                expect(Array.from(octree.nodeOffset)).to.deep.equal([0, 10, 0, 40, 0, 0]);
                expect(Array.from(octree.nodeSplats)).to.deep.equal([10, 8, 40, 30, 100, 80]);
                expect(resource.numSplats).to.equal(180);

                const u0Meta = parsed.unitMeta(0);
                expect(u0Meta.version).to.equal(2);
                expect(u0Meta.count).to.equal(18);
                expect(u0Meta.shN.count).to.equal(65536);
                expect(u0Meta.scales.codebook).to.have.lengthOf(256);

                resource.destroy();
            }
        });

        it('rejects bad magic, unsupported versions, and truncated buffers', function () {
            const { indexBuf, tablesBuf } = buildSyntheticStore({
                components: 7,
                groupsSpec: [{ id: 0, chunk: 0, bounds: [0, 0, 0, 1, 1, 1], levels: [[0, 0, 4]] }],
                unitsSpec: [{ level: 0, rows: 4 }]
            });

            const badMagic = indexBuf.slice(0);
            new DataView(badMagic).setUint32(0, 0xdeadbeef, true);
            expect(() => readChunkStore(badMagic, tablesBuf)).to.throw(/not a chunk-native index/);

            // v1 (component-major) is retired: no store of that shape is published any more
            const v1 = indexBuf.slice(0);
            new DataView(v1).setUint32(4, 1, true);
            expect(() => readChunkStore(v1, tablesBuf)).to.throw(/unsupported chunk-native index version: 1/);

            expect(() => readChunkStore(indexBuf.slice(0, indexBuf.byteLength - 4), tablesBuf)).to.throw(/size mismatch/);
            expect(() => readChunkStore(indexBuf, tablesBuf.slice(0, 16))).to.throw(/tables size mismatch/);
        });

        it('parses the real scratch WFCN store when present on disk', function () {
            const dir = '/workspace/scratch/semantic-streaming-7dec/stores/p1-hilbert-2K-shared-e1-id';
            if (!existsSync(`${dir}/index.bin`) || !existsSync(`${dir}/tables.bin`)) {
                this.skip();
                return;
            }
            const parsed = readChunkStore(readFileSync(`${dir}/index.bin`), readFileSync(`${dir}/tables.bin`));
            expect(parsed.store.levels).to.equal(8);
            expect(parsed.store.groups).to.equal(2012);
            expect(parsed.store.units).to.equal(1349);
            expect(parsed.store.components).to.equal(7);

            const resource = new GSplatOctreeResource(`${dir}/index.bin`, parsed.data, null);
            expect(resource.octree.nodeCount).to.equal(8 * 2012);
            expect(resource.octree.groupCount).to.equal(2012);
            expect(resource.numSplats).to.be.greaterThan(0);
            resource.destroy();
        });
    });

    describe('c1 flat-array bounds and order upload', function () {
        it('computes identical bounding spheres from flat nodeBoundsMinMax in GSplatInfo', function () {
            const octree = new GSplatOctree('/scene/lod-meta.json', {
                lodLevels: 1,
                filenames: ['0.sog'],
                hierarchical: true,
                tree: {
                    bound: { min: [-2, 0, 1], max: [4, 6, 9] },
                    children: [{
                        bound: { min: [-2, 0, 1], max: [4, 6, 9] },
                        level: 0,
                        lods: { 0: { file: 0, offset: 0, count: 16 } }
                    }]
                }
            });
            const node = new GraphNode('root');
            const parentPlacement = new GSplatPlacement(null, node, 0);
            const inst = new GSplatOctreeInstance(device, octree, parentPlacement);
            const fakeRes = { numSplats: 16, aabb: { center: { x: 0, y: 0, z: 0 }, halfExtents: { x: 1, y: 1, z: 1 } } };
            const filePlacement = new GSplatPlacement(fakeRes, node, 0, null, parentPlacement);
            filePlacement.intervals.set(0, { x: 0, y: 15 });

            const info = new GSplatInfo(device, fakeRes, filePlacement, inst);
            expect(info.numBoundsEntries).to.equal(1);
            expect(info.intervalAllocIds).to.deep.equal([inst.nodeAllocId[0]]);
            expect(info.intervalBoundsIndices).to.equal(null);

            const spheres = new Float32Array(4);
            info.writeBoundsSpheres(spheres, 0);
            // center = (1, 3, 5), halfExtents = (3, 3, 4), radius = sqrt(9+9+16) = sqrt(34)
            expect(spheres[0]).to.be.closeTo(1, 1e-6);
            expect(spheres[1]).to.be.closeTo(3, 1e-6);
            expect(spheres[2]).to.be.closeTo(5, 1e-6);
            expect(spheres[3]).to.be.closeTo(Math.sqrt(34), 1e-5);

            inst.destroy();
            octree.destroy();
        });

        it('uploads the whole WebGL order texture every time, and only the counted WebGPU order entries', function () {
            const uploads = [];
            const makeWorkBuffer = (isWebGPU) => {
                const wb = Object.create(GSplatWorkBuffer.prototype);
                wb.device = { isWebGPU };
                wb.streams = { textureDimensions: { x: 8 } };
                wb.uploadStream = {
                    upload: (data, target, offset, length) => uploads.push({ data, target, offset, length })
                };
                wb.orderTexture = {
                    writeRegion: () => expect.fail('the WebGL order upload never writes a region')
                };
                wb.orderBuffer = { byteSize: 8 * 8 * 4 };
                return wb;
            };
            const order = new Uint32Array(64);

            // texImage2D of the whole texture, also once its storage exists
            const webgl = makeWorkBuffer(false);
            webgl.setOrderData(order, 10);
            webgl.setOrderData(order, 10);
            expect(uploads).to.deep.equal([
                { data: order, target: webgl.orderTexture, offset: 0, length: 64 },
                { data: order, target: webgl.orderTexture, offset: 0, length: 64 }
            ]);

            uploads.length = 0;
            const webgpu = makeWorkBuffer(true);
            webgpu.setOrderData(order, 10);
            webgpu.setOrderData(order, 0);
            expect(uploads).to.deep.equal([
                { data: order, target: webgpu.orderBuffer, offset: 0, length: 10 },
                { data: order, target: webgpu.orderBuffer, offset: 0, length: 64 }
            ]);
        });

        it('sets GSplatInfo#movedLastUpdate false on non-transform dirty re-copy', function () {
            const node = new GraphNode('splat');
            const fakeRes = { numSplats: 4, aabb: { center: { x: 0, y: 0, z: 0 }, halfExtents: { x: 1, y: 1, z: 1 } } };
            const placement = new GSplatPlacement(fakeRes, node, 0);
            const info = new GSplatInfo(device, fakeRes, placement);

            // First update syncs transform; second update with markDirty() only re-copies without moving.
            info.update();
            placement.markDirty();
            expect(info.update()).to.equal(true);
            expect(info.movedLastUpdate).to.equal(false);

            node.setPosition(5, 0, 0);
            expect(info.update()).to.equal(true);
            expect(info.movedLastUpdate).to.equal(true);
        });
    });

    describe('Ruling 3(b) plan-driven store (Decisions a, c, d + T7)', function () {
        const makeTwoGroupStore = () => {
            // 2 groups, 3 levels (0 finest, 1 mid, 2 coarsest floor):
            //   unit 0 (L2 floor): g0 (10 rows), g1 (10 rows) -> 20 rows
            //   unit 1 (L1 mid):   g0 (40 rows), g1 (40 rows) -> 80 rows
            //   unit 2 (L0 fine):  g0 (100 rows)              -> 100 rows
            //   unit 3 (L0 fine):  g1 (100 rows)              -> 100 rows
            const { indexBuf, tablesBuf } = buildSyntheticStore({
                components: 7,
                groupsSpec: [
                    { id: 0, chunk: 0, bounds: [0, 0, 0, 1, 1, 1], levels: [[2, 0, 100], [1, 0, 40], [0, 0, 10]] },
                    { id: 1, chunk: 1, bounds: [2, 0, 0, 3, 1, 1], levels: [[3, 0, 100], [1, 40, 40], [0, 10, 10]] }
                ],
                unitsSpec: [
                    { level: 2, rows: 20 },
                    { level: 1, rows: 80 },
                    { level: 0, rows: 100 },
                    { level: 0, rows: 100 }
                ]
            });
            const parsed = readChunkStore(indexBuf, tablesBuf);
            const resource = new GSplatOctreeResource('/store/index.bin', parsed.data, null);
            return { parsed, resource, octree: resource.octree };
        };

        const drawnSplatsOf = (inst) => {
            let total = 0;
            for (let n = 0; n < inst.octree.nodeCount; n++) {
                if (inst.nodeLod[n] >= 0) total += inst.octree.nodeSplats[n];
            }
            return total;
        };

        const drawnLevelsByGroup = (inst) => {
            const { lodLevels: levels, groupCount: groups } = inst.octree;
            const out = new Array(groups).fill(-1);
            for (let g = 0; g < groups; g++) {
                for (let l = 0; l < levels; l++) {
                    const n = (levels - 1 - l) * groups + g;
                    if (inst.nodeLod[n] >= 0) {
                        expect(out[g], `group ${g} drawn twice`).to.equal(-1);
                        out[g] = l;
                    }
                }
            }
            return out;
        };

        const makeUnitRes = (parsed, pool, unitIndex, form, paletteTex) => {
            const meta = parsed.unitMeta(unitIndex);
            const parts = {
                means_l: makeRgbaTex(device, 4, 4, `u${unitIndex}_ml`),
                means_u: makeRgbaTex(device, 4, 4, `u${unitIndex}_mu`)
            };
            if (form >= GSPLAT_FORM_POINTS_COLOR) parts.sh0 = makeRgbaTex(device, 4, 4, `u${unitIndex}_sh0`);
            if (form >= GSPLAT_FORM_NO_SH) {
                parts.quats = makeRgbaTex(device, 4, 4, `u${unitIndex}_q`);
                parts.scales = makeRgbaTex(device, 4, 4, `u${unitIndex}_s`);
            }
            if (form >= GSPLAT_FORM_FULL) {
                parts.sh_labels = makeRgbaTex(device, 4, 4, `u${unitIndex}_shl`);
                parts.sh_centroids = paletteTex;
            }
            const centers = new Float32Array(meta.count * 3);
            return createChunkStoreUnitResource(device, meta, parts, { texturePool: pool, centers, form });
        };

        it('enforces drawn <= plannedBudget, 0 finer-than-planned rows, 0 coarsening holes, T7 floor form upgrades, and incremental work-buffer uploads', function () {
            const { parsed, resource, octree } = makeTwoGroupStore();
            const pool = new GSplatTexturePool();
            const paletteTex = pool.retain(makeRgbaTex(device, 960, 4, 'palette0'));

            const node = new GraphNode('store');
            const parentPlacement = new GSplatPlacement(resource, node, 0);
            const inst = new GSplatOctreeInstance(device, octree, parentPlacement);

            // Budget balancer must skip plan-driven instances completely.
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, 0),
                floorLevel: Int8Array.of(2, 2),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_FULL)
            });
            expect(inst.hasChunkPlan).to.equal(true);
            new GSplatBudgetBalancer().balance(new Map([[parentPlacement, inst]]), 1, true);
            expect(inst.treeRefined).to.equal(null);

            // Cold state: nothing resident -> 0 drawn, 0 holes violated until floor arrives.
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([-1, -1]);
            expect(drawnSplatsOf(inst)).to.equal(0);
            expect(inst.pendingLoadCount).to.equal(3); // units 0, 2, 3

            // Floor unit 0 arrives at points form -> both groups draw floor (20 <= 200 budget).
            const u0Points = makeUnitRes(parsed, pool, 0, GSPLAT_FORM_POINTS, paletteTex);
            octree.registerUnitResource(0, u0Points.resource, GSPLAT_FORM_POINTS);
            expect(inst.wantsUpdate()).to.equal(true);
            inst.update();
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([2, 2]);
            expect(drawnSplatsOf(inst)).to.equal(20);
            // First placement crosses activePlacements 0 -> 1, so set changed once.
            expect(inst.consumePlacementSetChanged()).to.equal(true);

            // Target unit 2 arrives at points form for group 0 -> g0 draws L0 (100), g1 stays L2 (10).
            // activePlacements stays > 0, so dirtyPlacementSetChanged stays false (incremental upload!).
            const u2Points = makeUnitRes(parsed, pool, 2, GSPLAT_FORM_POINTS, paletteTex);
            octree.registerUnitResource(2, u2Points.resource, GSPLAT_FORM_POINTS);
            inst.update();
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([0, 2]);
            expect(drawnSplatsOf(inst)).to.equal(110);
            expect(inst.consumePlacementSetChanged()).to.equal(false);
            expect(inst.consumeModifiedPlacements()).to.equal(true);
            // Floor unit 0 stays held (refCount >= 2: drawn by g1 AND floor-held by g0).
            expect(octree.fileRefCounts[0]).to.equal(2);

            // Target unit 3 arrives for group 1 -> both groups draw L0 (200 <= 200), floor unit 0 stays held!
            const u3Full = makeUnitRes(parsed, pool, 3, GSPLAT_FORM_FULL, paletteTex);
            octree.registerUnitResource(3, u3Full.resource, GSPLAT_FORM_FULL);
            inst.update();
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([0, 0]);
            expect(drawnSplatsOf(inst)).to.equal(200);
            expect(inst.consumePlacementSetChanged()).to.equal(false);
            // Floor unit 0 is no longer drawn (g1 moved to u3 -> u0 in removedCandidates),
            // but _planHeld keeps floor refCount >= 1 so retiring u0's placement leaves it resident!
            expect(inst.removedCandidates.has(0)).to.equal(true);
            octree.decRefCount(0, 0); // simulate world-state retire of u0's placement
            inst.removedCandidates.clear();
            expect(octree.fileRefCounts[0]).to.equal(1);
            expect(octree.fileResources.has(0)).to.equal(true);

            // T7 LAW: Upgrade non-drawn held floor unit 0 in place from points -> full!
            const prevU0Centers = u0Points.resource.centers;
            const prevU0MeansL = u0Points.resource.gsplatData.means_l;
            const u0Upgraded = octree.upgradeUnitResourceParts(0, device, parsed.unitMeta(0), {
                sh0: makeRgbaTex(device, 4, 4, 'u0_sh0_up'),
                quats: makeRgbaTex(device, 4, 4, 'u0_q_up'),
                scales: makeRgbaTex(device, 4, 4, 'u0_s_up'),
                sh_labels: makeRgbaTex(device, 4, 4, 'u0_shl_up'),
                sh_centroids: paletteTex
            }, GSPLAT_FORM_FULL, { texturePool: pool });
            expect(inferUnitPartsForm(u0Upgraded.resource.gsplatData)).to.equal(GSPLAT_FORM_FULL);
            expect(u0Upgraded.resource.centers).to.equal(prevU0Centers); // reused, zero readback
            expect(u0Upgraded.resource.gsplatData.means_l).to.equal(prevU0MeansL); // reused GPU texture
            expect(octree.getUnitForm(0)).to.equal(GSPLAT_FORM_FULL);
            expect(pool.getRefCount(prevU0MeansL)).to.equal(1); // old resource destroyed immediately (refCount 0)

            // Upgrade drawn unit 2 in place from points -> points+colour -> incremental upload, new allocId!
            const nodeG0L0 = (3 - 1 - 0) * 2 + 0;
            const allocBefore = inst.nodeAllocId[nodeG0L0];
            octree.upgradeUnitResourceParts(2, device, parsed.unitMeta(2), {
                sh0: makeRgbaTex(device, 4, 4, 'u2_sh0_up')
            }, GSPLAT_FORM_POINTS_COLOR, { texturePool: pool });
            inst.update();
            inst.applyLodChanges({});
            expect(inst.nodeAllocId[nodeG0L0]).to.not.equal(allocBefore);
            expect(inst.consumePlacementSetChanged()).to.equal(false);
            expect(inst.consumeModifiedPlacements()).to.equal(true);
            expect(inst.filePlacements[2].resource).to.equal(octree.getFileResource(2));
            expect(octree.getUnitForm(2)).to.equal(GSPLAT_FORM_POINTS_COLOR);

            // COARSENING LAW (Ruling 8(a) + Decision d):
            // Plan coarsens both groups to L1 (budget = 80), with L1 unit 1 NOT loaded yet and L0 units 2 & 3 resident!
            // MUST draw floor L2 (20 <= 80), MUST draw 0 finer-than-planned L0 rows (no CUT_FALLBACK!),
            // MUST open 0 holes, and MUST draw upgraded FULL-form floor resource (T7)!
            inst.setChunkPlan({
                targetLevel: Int8Array.of(1, 1),
                floorLevel: Int8Array.of(2, 2),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_FULL)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([2, 2]);
            expect(drawnSplatsOf(inst)).to.equal(20);
            expect(drawnSplatsOf(inst)).to.be.at.most(80);
            expect(inst.filePlacements[0].resource).to.equal(u0Upgraded.resource);
            expect(inst.removedCandidates.has(2)).to.equal(true);
            expect(inst.removedCandidates.has(3)).to.equal(true);
            expect(inst.hasImmediateEvict()).to.equal(true);

            // Simulate cooldown-0 retire: dropped L0 units 2 & 3 free immediately!
            for (const u of inst.removedCandidates) {
                octree.decRefCount(u, 0);
            }
            inst.removedCandidates.clear();
            expect(octree.fileResources.has(2)).to.equal(false);
            expect(octree.fileResources.has(3)).to.equal(false);
            expect(octree.fileResources.has(0)).to.equal(true);
            // Shared palette remains retained by pool + unit 0.
            expect(pool.getRefCount(paletteTex)).to.equal(2);

            inst.destroy();
            resource.destroy();
            // After store teardown, only pool's own palette ref remains until pool.destroy().
            expect(pool.getRefCount(paletteTex)).to.equal(1);
            pool.destroy();
            expect(pool.getRefCount(paletteTex)).to.equal(0);
        });

        // Catches a floor fetched below its target's form staying pending forever (loadingCount > 0).
        it('requests and settles a coarse floor at its own floorForm, below its target\'s form', function () {
            const { parsed, resource, octree } = makeTwoGroupStore();
            const pool = new GSplatTexturePool();
            const paletteTex = pool.retain(makeRgbaTex(device, 960, 4, 'palette0'));
            const inst = new GSplatOctreeInstance(device, octree, new GSplatPlacement(resource, new GraphNode('store'), 0));

            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_NONE),
                floorForm: Uint8Array.of(GSPLAT_FORM_NO_SH, GSPLAT_FORM_NONE)
            });
            inst.applyLodChanges({});
            expect(octree.fileForm[2]).to.equal(GSPLAT_FORM_FULL);
            expect(octree.fileForm[0]).to.equal(GSPLAT_FORM_NO_SH);
            expect([...inst.prefetchPending].sort()).to.deep.equal([0, 2]);

            octree.registerUnitResource(0, makeUnitRes(parsed, pool, 0, GSPLAT_FORM_NO_SH, paletteTex).resource, GSPLAT_FORM_NO_SH);
            inst.update();
            inst.applyLodChanges({});
            expect([...inst.prefetchPending]).to.deep.equal([2]);

            octree.registerUnitResource(2, makeUnitRes(parsed, pool, 2, GSPLAT_FORM_FULL, paletteTex).resource, GSPLAT_FORM_FULL);
            inst.update();
            inst.applyLodChanges({});
            expect(drawnLevelsByGroup(inst)).to.deep.equal([0, -1]);
            expect(inst.prefetchPending.size).to.equal(0);

            inst.destroy();
            resource.destroy();
            pool.destroy();
        });

        it('evicts dropped units with cooldown 0 on first sorted GSplatWorld retire (resident == planned)', function () {
            const { parsed, resource, octree } = makeTwoGroupStore();
            const pool = new GSplatTexturePool();
            const paletteTex = pool.retain(makeRgbaTex(device, 960, 4, 'palette0'));
            const releasedUnits = [];
            octree.onUnitReleased = u => releasedUnits.push(u);

            const gsplatParams = new GSplatParams(device);
            gsplatParams.cooldownTicks = 100; // legacy default is 100; plan drops MUST use cooldown 0
            const scene = { gsplat: gsplatParams };
            const world = new GSplatWorld(device, scene, gsplatParams);
            // Stub workBuffer.render so NullGraphicsDevice exercises the real GSplatWorld state machine
            world._workBuffer.render = () => {};

            const node = new GraphNode('store');
            const parentPlacement = new GSplatPlacement(resource, node, 0);
            const cam = makeCamera();
            world.reconcile([parentPlacement]);

            const inst = world._octreeInstances.get(parentPlacement);
            expect(inst).to.not.equal(undefined);

            // Register floor (u0) and target (u2) for group 0.
            const u0 = makeUnitRes(parsed, pool, 0, GSPLAT_FORM_FULL, paletteTex);
            const u2 = makeUnitRes(parsed, pool, 2, GSPLAT_FORM_FULL, paletteTex);
            const u2MeansL = u2.resource.gsplatData.means_l;
            octree.registerUnitResource(0, u0.resource, GSPLAT_FORM_FULL);
            octree.registerUnitResource(2, u2.resource, GSPLAT_FORM_FULL);

            // Plan draws g0 at L0 (unit 2) with floor L2 (unit 0), excludes g1.
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_NONE)
            });

            const upd = { newVersion: false, overdrawDirty: false, sortNeeded: false };
            const mark = { rebuilt: false, count: 0, textureSize: 0 };
            world.update(cam, true, true, upd);
            expect(upd.newVersion).to.equal(true);
            const v1 = world.lastWorldStateVersion;
            world.markSorted(v1, world.getState(v1).totalActiveSplats, cam, false, mark);
            expect(octree.fileResources.size).to.equal(2);
            expect(world.getState(v1).totalActiveSplats).to.equal(100);

            // Moving the camera alone on a plan-driven store must NOT trigger a full LOD update!
            cam.setPosition(10, 0, 0);
            expect(world.fullUpdateWanted(cam)).to.equal(false);

            // Upgrading drawn unit 2 in place keeps fullRebuild === false (incremental work-buffer upload!).
            const u2PointsUp = octree.upgradeUnitResourceParts(2, device, parsed.unitMeta(2), {
                sh0: makeRgbaTex(device, 4, 4, 'u2_sh0_2')
            }, GSPLAT_FORM_FULL, { texturePool: pool });
            expect(world.fullUpdateWanted(cam)).to.equal(true);
            world.update(cam, true, true, upd);
            expect(upd.newVersion).to.equal(true);
            const v2 = world.lastWorldStateVersion;
            expect(world.getState(v2).fullRebuild).to.equal(false);
            world.markSorted(v2, world.getState(v2).totalActiveSplats, cam, false, mark);
            GSplatResourceCleanup.process(device);
            expect(u2PointsUp.resource.refCount).to.equal(1);

            // Drop g0 completely -> unit 0 (non-drawn floor) frees immediately; unit 2 retires at cooldown 0 on first sort!
            inst.setChunkPlan({
                targetLevel: Int8Array.of(-1, -1),
                floorLevel: Int8Array.of(-1, -1),
                form: Uint8Array.of(GSPLAT_FORM_NONE, GSPLAT_FORM_NONE)
            });
            world.update(cam, true, true, upd);
            expect(upd.newVersion).to.equal(true);
            expect(octree.fileResources.has(0)).to.equal(false); // non-drawn floor freed immediately
            expect(octree.fileResources.has(2)).to.equal(true);  // drawn unit alive until state v3 sorts!

            const v3 = world.lastWorldStateVersion;
            world.markSorted(v3, world.getState(v3).totalActiveSplats, cam, false, mark);
            GSplatResourceCleanup.process(device);

            expect(octree.fileResources.size).to.equal(0);
            expect(octree.cooldowns.size).to.equal(0);
            expect(releasedUnits).to.deep.equal([0, 2]);
            expect(pool.getRefCount(u2MeansL)).to.equal(0); // VRAM freed immediately, 0 cooldown ticks!
            // Cooldown-0 retire of an already-dropped unit must NOT spuriously re-trigger a full LOD pass!
            expect(world.fullUpdateWanted(cam)).to.equal(false);

            world.destroy();
            resource.destroy();
            pool.destroy();
        });

        it('keeps shared textures alive during upgradeUnitResourceParts even when options.texturePool is omitted', function () {
            const { indexBuf, tablesBuf } = buildSyntheticStore({
                components: 6,
                groupsSpec: [{ id: 1, chunk: 1, bounds: [0, 0, 0, 1, 1, 1], levels: [[0, 0, 16]] }],
                unitsSpec: [{ level: 0, rows: 16 }]
            });
            const parsed = readChunkStore(indexBuf, tablesBuf);
            const octree = new GSplatOctree('store/index.bin', parsed.data);

            const ml = makeRgbaTex(device, 4, 4, 'unpooled_ml');
            const mu = makeRgbaTex(device, 4, 4, 'unpooled_mu');
            let mlDestroyed = 0;
            const origDestroy = ml.destroy.bind(ml);
            ml.destroy = () => {
                mlDestroyed++;
                origDestroy();
            };

            const initial = createChunkStoreUnitResource(device, parsed.unitMeta(0), {
                means_l: ml,
                means_u: mu
            });
            octree.registerUnitResource(0, initial.resource, initial.form);

            const upgraded = octree.upgradeUnitResourceParts(0, device, parsed.unitMeta(0), {
                sh0: makeRgbaTex(device, 4, 4, 'unpooled_sh0')
            });
            expect(upgraded.form).to.equal(GSPLAT_FORM_POINTS_COLOR);
            expect(upgraded.resource.gsplatData.means_l).to.equal(ml);
            expect(mlDestroyed).to.equal(0);

            expect(octree.releaseUnitResource(0, true)).to.equal(true);
            expect(mlDestroyed).to.equal(1);

            octree.destroy();
        });

        it('treats SOG v2 with scales but missing quats as points form (no undeclared quats sampler)', function () {
            const { indexBuf, tablesBuf } = buildSyntheticStore({
                components: 6,
                groupsSpec: [{ id: 1, chunk: 1, bounds: [0, 0, 0, 1, 1, 1], levels: [[0, 0, 16]] }],
                unitsSpec: [{ level: 0, rows: 16 }]
            });
            const parsed = readChunkStore(indexBuf, tablesBuf);

            const built = createChunkStoreUnitResource(device, parsed.unitMeta(0), {
                means_l: makeRgbaTex(device, 4, 4, 'sq_ml'),
                means_u: makeRgbaTex(device, 4, 4, 'sq_mu'),
                scales: makeRgbaTex(device, 4, 4, 'sq_scales')
            });
            expect(built.resource.streams.textures.has('quats')).to.equal(false);
            expect(built.resource.streams.textures.has('scales')).to.equal(false);
            const defines = new Map();
            built.resource.configureMaterialDefines(defines);
            expect(defines.has('SOG_POINTS')).to.equal(true);
            expect(built.resource.parameters.has('sog_point_size')).to.equal(true);

            built.resource.destroy();
        });

        it('descends and re-ascends renderForm on resident FULL units without re-fetching or dropping textures', function () {
            const { parsed, resource, octree } = makeTwoGroupStore();
            const pool = new GSplatTexturePool();
            const paletteTex = pool.retain(makeRgbaTex(device, 960, 4, 'palette_desc'));

            const node = new GraphNode('store');
            const parentPlacement = new GSplatPlacement(resource, node, 0);
            const inst = new GSplatOctreeInstance(device, octree, parentPlacement);

            const u2 = makeUnitRes(parsed, pool, 2, GSPLAT_FORM_FULL, paletteTex);
            octree.registerUnitResource(2, u2.resource, GSPLAT_FORM_FULL);

            // Initial plan: g0 at L0 FULL.
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_NONE)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(inst.consumeModifiedPlacements()).to.equal(true);
            expect(inst.consumePlacementSetChanged()).to.equal(true);

            const nodeG0L0 = (3 - 1 - 0) * 2 + 0;
            const definesOf = (res) => {
                const d = new Map();
                res.configureMaterialDefines(d);
                return d;
            };
            const placement = inst.filePlacements[2];
            const infoFull = new GSplatInfo(device, u2.resource, placement, inst);
            expect(u2.resource.renderForm).to.equal(GSPLAT_FORM_FULL);
            expect(infoFull.hasSphericalHarmonics).to.equal(true);
            expect(definesOf(u2.resource).get('SH_BANDS')).to.equal(3);
            expect(definesOf(u2.resource).has('SOG_POINTS')).to.equal(false);
            expect(definesOf(u2.resource).has('SOG_NO_COLOR')).to.equal(false);
            infoFull.destroy();

            // Descend to NO_SH: zero fetches, SH disabled, geometry intact, incremental allocId bump.
            const allocFull = inst.nodeAllocId[nodeG0L0];
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_NO_SH, GSPLAT_FORM_NONE)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(inst.nodeAllocId[nodeG0L0]).to.not.equal(allocFull);
            expect(inst.consumeModifiedPlacements()).to.equal(true);
            expect(inst.consumePlacementSetChanged()).to.equal(false);
            expect(u2.resource.renderForm).to.equal(GSPLAT_FORM_NO_SH);
            expect(definesOf(u2.resource).get('SH_BANDS')).to.equal(0);
            expect(definesOf(u2.resource).has('SOG_POINTS')).to.equal(false);
            expect(definesOf(u2.resource).has('SOG_NO_COLOR')).to.equal(false);
            const infoNoSh = new GSplatInfo(device, u2.resource, placement, inst);
            expect(infoNoSh.hasSphericalHarmonics).to.equal(false);
            infoNoSh.destroy();

            // Descend to POINTS_COLOR: SOG_POINTS active, sh0 colour preserved, point uniforms populated.
            const allocNoSh = inst.nodeAllocId[nodeG0L0];
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_POINTS_COLOR, GSPLAT_FORM_NONE)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(inst.nodeAllocId[nodeG0L0]).to.not.equal(allocNoSh);
            expect(u2.resource.renderForm).to.equal(GSPLAT_FORM_POINTS_COLOR);
            expect(u2.resource.parameters.has('sog_point_size')).to.equal(true);
            expect(u2.resource.parameters.has('sog_point_color')).to.equal(true);
            expect(definesOf(u2.resource).has('SOG_POINTS')).to.equal(true);
            expect(definesOf(u2.resource).has('SOG_NO_COLOR')).to.equal(false);
            expect(definesOf(u2.resource).get('SH_BANDS')).to.equal(0);

            // Descend to POINTS: both SOG_POINTS and SOG_NO_COLOR active.
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_POINTS, GSPLAT_FORM_NONE)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(u2.resource.renderForm).to.equal(GSPLAT_FORM_POINTS);
            expect(definesOf(u2.resource).has('SOG_POINTS')).to.equal(true);
            expect(definesOf(u2.resource).has('SOG_NO_COLOR')).to.equal(true);

            // Ascend back to FULL: textures still resident, instant toggle back with zero fetches!
            const allocPoints = inst.nodeAllocId[nodeG0L0];
            inst.setChunkPlan({
                targetLevel: Int8Array.of(0, -1),
                floorLevel: Int8Array.of(2, -1),
                form: Uint8Array.of(GSPLAT_FORM_FULL, GSPLAT_FORM_NONE)
            });
            inst.update();
            inst.applyLodChanges({});
            expect(inst.nodeAllocId[nodeG0L0]).to.not.equal(allocPoints);
            expect(inst.prefetchPending.has(2)).to.equal(false);
            expect(u2.resource.renderForm).to.equal(GSPLAT_FORM_FULL);
            expect(definesOf(u2.resource).get('SH_BANDS')).to.equal(3);
            expect(definesOf(u2.resource).has('SOG_POINTS')).to.equal(false);
            expect(definesOf(u2.resource).has('SOG_NO_COLOR')).to.equal(false);
            expect(pool.getRefCount(paletteTex)).to.equal(2); // retained throughout

            inst.destroy();
            resource.destroy();
            pool.destroy();
        });

        it('matches both store.json and index.bin in GSplatChunkStoreParser and preserves unitLevel on aliased units', function () {
            const parser = new GSplatChunkStoreParser({});
            expect(parser.canParse({ basename: 'store.json' })).to.equal(true);
            expect(parser.canParse({ basename: 'index.bin' })).to.equal(true);
            expect(parser.canParse({ basename: 'lod-meta.json' })).to.equal(false);
            expect(parser.canParse({ basename: 'meta.json' })).to.equal(false);

            // Unit 0 lives at level 1 but is aliased by level 0 of group 0.
            const { indexBuf, tablesBuf } = buildSyntheticStore({
                components: 7,
                groupsSpec: [{ id: 1, chunk: 1, bounds: [0, 0, 0, 1, 1, 1], levels: [[0, 0, 10], [0, 0, 10]] }],
                unitsSpec: [{ level: 1, rows: 10 }]
            });
            const parsed = readChunkStore(indexBuf, tablesBuf);
            const octree = new GSplatOctree('/store/store.json', parsed.data);
            expect(octree.files[0].lodLevel).to.equal(1);
            octree.destroy();
        });

        describe('contiguous interval coalescing', function () {
            // 1 level, 5 groups. Unit 0 packs its groups in Hilbert order, not group order:
            //   g1 [0, 10), g2 [10, 30), g0 [30, 40), gap, g3 [50, 55); unit 1 holds g4 [0, 8).
            // With one level, node n is group n.
            const makeHilbertStore = () => {
                const { indexBuf, tablesBuf } = buildSyntheticStore({
                    groupsSpec: [
                        { id: 0, chunk: 0, bounds: [0, 0, 0, 1, 1, 1], levels: [[0, 30, 10]] },
                        { id: 1, chunk: 1, bounds: [1, 0, 0, 2, 1, 1], levels: [[0, 0, 10]] },
                        { id: 2, chunk: 2, bounds: [2, 0, 0, 3, 1, 1], levels: [[0, 10, 20]] },
                        { id: 3, chunk: 3, bounds: [3, 0, 0, 4, 2, 1], levels: [[0, 50, 5]] },
                        { id: 4, chunk: 4, bounds: [10, 10, 10, 11, 11, 11], levels: [[1, 0, 8]] }
                    ],
                    unitsSpec: [{ level: 0, rows: 55 }, { level: 0, rows: 8 }]
                });
                const parsed = readChunkStore(indexBuf, tablesBuf);
                const resource = new GSplatOctreeResource('/store/index.bin', parsed.data, null);
                const { octree } = resource;
                const pool = new GSplatTexturePool();
                for (const u of [0, 1]) {
                    octree.registerUnitResource(u, makeUnitRes(parsed, pool, u, GSPLAT_FORM_POINTS).resource, GSPLAT_FORM_POINTS);
                }
                const inst = new GSplatOctreeInstance(device, octree, new GSplatPlacement(resource, new GraphNode('store'), 0));
                const plan = (targets, form = GSPLAT_FORM_FULL) => {
                    inst.setChunkPlan({
                        targetLevel: Int8Array.from(targets),
                        form: Uint8Array.from(targets, t => (t < 0 ? GSPLAT_FORM_NONE : form))
                    });
                    inst.update();
                    inst.applyLodChanges({});
                };
                const infoOf = (fileIndex) => {
                    const placement = inst.filePlacements[fileIndex];
                    return new GSplatInfo(device, placement.resource, placement, inst);
                };
                const teardown = () => {
                    inst.destroy();
                    resource.destroy();
                    pool.destroy();
                };
                return { parsed, octree, inst, pool, plan, infoOf, teardown };
            };

            it('merges a unit\'s contiguous nodes in offset order, split at gaps, culled by the file\'s bounds', function () {
                const { octree, inst, plan, infoOf, teardown } = makeHilbertStore();
                plan([0, 0, 0, 0, 0]);

                const info = infoOf(0);
                expect(info.intervals).to.deep.equal([0, 40, 50, 55]);
                expect(info.intervalNodeIndices).to.deep.equal([1, 3]);
                expect(info.intervalAllocIds).to.deep.equal([inst.nodeAllocId[1], inst.nodeAllocId[3]]);
                // a merged run is culled by its file's sphere, a lone node by its own
                expect(info.intervalBoundsIndices).to.deep.equal([octree.nodeCount + 0, 3]);
                expect(info.activeSplats).to.equal(45);
                expect(info.numBoundsEntries).to.equal(octree.nodeCount + 2);

                expect(Array.from(octree.fileBoundsMinMax)).to.deep.equal([0, 0, 0, 4, 2, 1, 10, 10, 10, 11, 11, 11]);
                const spheres = new Float32Array(info.numBoundsEntries * 4);
                info.writeBoundsSpheres(spheres, 0);
                expect(Array.from(spheres.subarray(0, 4))).to.deep.equal([0.5, 0.5, 0.5, Math.fround(Math.sqrt(0.75))]);
                expect(Array.from(spheres.subarray(20, 24))).to.deep.equal([2, 1, 0.5, Math.fround(Math.sqrt(5.25))]);
                expect(Array.from(spheres.subarray(24, 28))).to.deep.equal([10.5, 10.5, 10.5, Math.fround(Math.sqrt(0.75))]);

                // the GPU intervals carry each run's bounds index
                const intervalData = buildGSplatIntervalData({ splats: [info], totalIntervals: 2 });
                expect(intervalData[2]).to.equal(info.boundsBaseIndex + octree.nodeCount);
                expect(intervalData[6]).to.equal(info.boundsBaseIndex + 3);

                // per node state stays per node
                expect(Array.from(inst.nodeLod)).to.deep.equal([0, 0, 0, 0, 0]);
                expect(inst.filePlacements[0].intervals.size).to.equal(4);

                info.destroy();
                teardown();
            });

            it('refreshes a merged run\'s SH colour by its file\'s nearest node, not its first node', function () {
                const { octree, inst, plan, infoOf, teardown } = makeHilbertStore();
                // g0 [0, 1] is 2 away, the run's first node g1 [1, 2] 3 away, the lone g3 [3, 4] 5 away
                inst._cameraPos.set(-2, 0.5, 0.5);
                plan([0, 0, 0, 0, 0]);
                expect(inst.nodeDistSq[1]).to.equal(9);
                expect(inst.nodeDistSq[octree.nodeCount + 0]).to.equal(4);

                const info = infoOf(0);
                info.update = () => false;
                Object.defineProperty(info, 'hasSphericalHarmonics', { value: true });
                const refreshed = [];
                const world = Object.create(GSplatWorld.prototype);
                world._gsplat = { colorUpdateAngle: 45 };
                world._allocationMap = new Map();
                world._bufferCopyUploaded = 0;
                world.calculateColorCameraDeltas = () => ({ translationDelta: 2.5, refreshAll: false });
                world.getDebugColors = () => null;
                world._workBuffer = { renderColor: (splats, camera, colors, allocIds) => refreshed.push(...allocIds) };

                // 2.5 moved passes the nearest node's 2 but neither the first node's 3 nor g3's 5
                world.applyWorkBufferUpdates({ splats: [info] }, makeCamera());
                expect(refreshed).to.deep.equal([inst.nodeAllocId[1]]);

                info.destroy();
                teardown();
            });

            it('keeps a run\'s allocation while its unit is unchanged, resized from its end, and renews it on upgrade', function () {
                const { parsed, inst, pool, plan, infoOf, teardown } = makeHilbertStore();
                plan([0, 0, 0, 0, 0]);
                const before = infoOf(0);
                const allocIds = before.intervalAllocIds.slice();

                // a change to another unit leaves this one's runs as they are
                plan([0, 0, 0, 0, -1]);
                const unchanged = infoOf(0);
                expect(unchanged.intervalAllocIds).to.deep.equal(allocIds);

                // the info is a snapshot: destroying it or re-planning leaves the others intact
                before.destroy();
                plan([0, 0, -1, 0, -1]);
                expect(unchanged.intervals).to.deep.equal([0, 40, 50, 55]);
                const resized = infoOf(0);
                expect(resized.intervals).to.deep.equal([0, 10, 30, 40, 50, 55]);
                expect(resized.intervalAllocIds).to.deep.equal([allocIds[0], inst.nodeAllocId[0], allocIds[1]]);
                expect(resized.intervalBoundsIndices).to.deep.equal([1, 0, 3]);

                // an upgrade to the planned form swaps the unit's resource: every run copies again
                inst.octree.upgradeUnitResourceParts(0, device, parsed.unitMeta(0), {
                    sh0: makeRgbaTex(device, 4, 4, 'u0_sh0_up'),
                    quats: makeRgbaTex(device, 4, 4, 'u0_q_up'),
                    scales: makeRgbaTex(device, 4, 4, 'u0_s_up'),
                    sh_labels: makeRgbaTex(device, 4, 4, 'u0_shl_up'),
                    sh_centroids: pool.retain(makeRgbaTex(device, 960, 4, 'palette'))
                }, GSPLAT_FORM_FULL, { texturePool: pool });
                inst.update();
                inst.applyLodChanges({});
                const upgraded = infoOf(0);
                expect(upgraded.intervals).to.deep.equal(resized.intervals);
                expect(upgraded.intervalAllocIds).to.deep.equal([inst.nodeAllocId[1], inst.nodeAllocId[0], inst.nodeAllocId[3]]);
                expect(upgraded.intervalAllocIds).to.not.include.members(resized.intervalAllocIds);

                // so does a lower planned form, rendered from the same resource
                plan([0, 0, -1, 0, -1], GSPLAT_FORM_NO_SH);
                const descended = infoOf(0);
                expect(descended.intervalAllocIds).to.deep.equal([inst.nodeAllocId[1], inst.nodeAllocId[0], inst.nodeAllocId[3]]);
                expect(descended.intervalAllocIds).to.not.include.members(upgraded.intervalAllocIds);

                // without a plan, every node keeps its own interval, in insertion order
                inst.setChunkPlan(null);
                const legacy = infoOf(0);
                expect(legacy.intervals).to.deep.equal([30, 40, 0, 10, 50, 55]);
                expect(legacy.intervalNodeIndices).to.deep.equal([0, 1, 3]);
                expect(legacy.intervalBoundsIndices).to.equal(null);
                expect(legacy.numBoundsEntries).to.equal(inst.octree.nodeCount);

                teardown();
            });
        });

        describe('shared codebook texture', function () {
            it('shares one codebook texture between units and form upgrades, destroying it with its last unit', function () {
                const { parsed, resource, octree } = makeTwoGroupStore();
                const pool = new GSplatTexturePool();
                const u0 = makeUnitRes(parsed, pool, 0, GSPLAT_FORM_POINTS);
                const u1 = makeUnitRes(parsed, pool, 1, GSPLAT_FORM_POINTS);
                const codebook = u0.resource.gsplatData.codebookTexture;
                expect(codebook).to.not.equal(null);
                expect(u1.resource.gsplatData.codebookTexture).to.equal(codebook);
                expect(u1.resource.streams.textures.get('sogCodebook')).to.equal(codebook);
                expect(pool.getRefCount(codebook)).to.equal(2);

                // only a unit's own sources are released after upload, never the shared codebook's
                let codebookSourceReleases = 0;
                codebook.setReleaseSourceAfterUpload = () => codebookSourceReleases++;
                u0.resource.releaseTextureSources();
                expect(codebookSourceReleases).to.equal(0);
                expect(u0.resource.gsplatData.means_l.releaseSourceAfterUpload).to.equal(true);

                // an upgraded unit keeps the codebook, and its replaced snapshot releases its hold
                octree.registerUnitResource(0, u0.resource, GSPLAT_FORM_POINTS);
                const upgraded = octree.upgradeUnitResourceParts(0, device, parsed.unitMeta(0), {
                    sh0: makeRgbaTex(device, 4, 4, 'u0_sh0_up')
                }, GSPLAT_FORM_POINTS_COLOR, { texturePool: pool });
                expect(upgraded.resource.gsplatData.codebookTexture).to.equal(codebook);
                expect(pool.getRefCount(codebook)).to.equal(2);

                // a destroyed unit leaves the codebook its sibling draws with
                u1.resource.destroy();
                expect(pool.getRefCount(codebook)).to.equal(1);
                expect(codebook.device).to.equal(device);

                // the last unit destroys it, and the next unit gets a new one
                expect(octree.releaseUnitResource(0, true)).to.equal(true);
                expect(pool.getRefCount(codebook)).to.equal(0);
                expect(codebook.device).to.equal(null);
                const u2 = makeUnitRes(parsed, pool, 2, GSPLAT_FORM_POINTS);
                expect(u2.resource.gsplatData.codebookTexture).to.not.equal(codebook);
                expect(pool.getRefCount(u2.resource.gsplatData.codebookTexture)).to.equal(1);

                u2.resource.destroy();
                resource.destroy();
            });

            it('gives a unit upgraded from an unpooled one the shared codebook, destroying the unpooled one\'s', function () {
                const { parsed, octree } = makeTwoGroupStore();
                const initial = createChunkStoreUnitResource(device, parsed.unitMeta(0), {
                    means_l: makeRgbaTex(device, 4, 4, 'unpooled_ml'),
                    means_u: makeRgbaTex(device, 4, 4, 'unpooled_mu')
                });
                const ownCodebook = initial.resource.gsplatData.codebookTexture;
                octree.registerUnitResource(0, initial.resource, initial.form);

                const upgraded = octree.upgradeUnitResourceParts(0, device, parsed.unitMeta(0), {
                    sh0: makeRgbaTex(device, 4, 4, 'unpooled_sh0')
                });
                const sharedCodebook = upgraded.resource.gsplatData.codebookTexture;
                expect(sharedCodebook).to.not.equal(ownCodebook);
                expect(ownCodebook.device).to.equal(null);
                expect(sharedCodebook.device).to.equal(device);

                expect(octree.releaseUnitResource(0, true)).to.equal(true);
                expect(sharedCodebook.device).to.equal(null);
                octree.destroy();
            });
        });
    });
});
