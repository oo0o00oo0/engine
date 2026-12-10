import { expect } from 'chai';

import { Mat4 } from '../../../src/core/math/mat4.js';
import { Vec3 } from '../../../src/core/math/vec3.js';
import { PROJECTION_ORTHOGRAPHIC, PROJECTION_PERSPECTIVE, WORKBUFFER_UPDATE_AUTO } from '../../../src/scene/constants.js';
import { GraphNode } from '../../../src/scene/graph-node.js';
import { GSplatWorld } from '../../../src/scene/gsplat-unified/gsplat-world.js';

describe('GSplatWorld#calculateColorCameraDeltas', function () {

    // A camera with only the properties the color update reads. Its orientation has a normalized
    // forward that does not dot with itself to exactly 1.
    const makeCamera = (projection) => {
        const camera = new GraphNode();
        camera.camera = { projection };
        camera.setEulerAngles(42, 17, 29);
        return camera;
    };

    // A world whose colors were last evaluated for the camera in its current pose.
    const makeWorld = (camera, colorUpdateAngle) => {
        const world = Object.create(GSplatWorld.prototype);
        world._gsplat = { colorUpdateAngle };
        world._colorViewForward = new Vec3();
        world._lastColorUpdateCameraPos = new Vec3();
        world._recordColorView(camera);
        world.updateColorCameraTracking(camera);
        return world;
    };

    describe('orthographic camera', function () {

        it('does not refresh a stationary camera when colorUpdateAngle is 0', function () {
            const camera = makeCamera(PROJECTION_ORTHOGRAPHIC);
            const world = makeWorld(camera, 0);
            expect(world.calculateColorCameraDeltas(camera).refreshAll).to.equal(false);
        });

        it('refreshes on any rotation when colorUpdateAngle is 0', function () {
            const camera = makeCamera(PROJECTION_ORTHOGRAPHIC);
            const world = makeWorld(camera, 0);
            camera.rotateLocal(0, 0.01, 0);
            expect(world.calculateColorCameraDeltas(camera).refreshAll).to.equal(true);
        });

        it('refreshes once the camera has rotated by colorUpdateAngle', function () {
            const camera = makeCamera(PROJECTION_ORTHOGRAPHIC);
            const world = makeWorld(camera, 10);
            camera.rotateLocal(0, 5, 0);
            expect(world.calculateColorCameraDeltas(camera).refreshAll).to.equal(false);
            camera.rotateLocal(0, 15, 0);
            expect(world.calculateColorCameraDeltas(camera).refreshAll).to.equal(true);
        });

        it('ignores camera translation', function () {
            const camera = makeCamera(PROJECTION_ORTHOGRAPHIC);
            const world = makeWorld(camera, 0);
            camera.translate(1, 2, 3);
            const deltas = world.calculateColorCameraDeltas(camera);
            expect(deltas.refreshAll).to.equal(false);
            expect(deltas.translationDelta).to.equal(0);
        });
    });

    describe('perspective camera', function () {

        it('reports translation without refreshing all colors', function () {
            const camera = makeCamera(PROJECTION_PERSPECTIVE);
            const world = makeWorld(camera, 10);
            camera.translate(0, 0, 2);
            const deltas = world.calculateColorCameraDeltas(camera);
            expect(deltas.refreshAll).to.equal(false);
            expect(deltas.translationDelta).to.be.closeTo(2, 1e-6);
        });
    });

    it('refreshes when the projection changes', function () {
        const camera = makeCamera(PROJECTION_ORTHOGRAPHIC);
        expect(makeWorld(camera, 10).calculateColorCameraDeltas(camera).refreshAll).to.equal(false);

        const orthoWorld = makeWorld(camera, 10);
        camera.camera.projection = PROJECTION_PERSPECTIVE;
        expect(orthoWorld.calculateColorCameraDeltas(camera).refreshAll).to.equal(true);

        const perspectiveWorld = makeWorld(camera, 10);
        camera.camera.projection = PROJECTION_ORTHOGRAPHIC;
        expect(perspectiveWorld.calculateColorCameraDeltas(camera).refreshAll).to.equal(true);
    });
});

describe('GSplatWorld#rebuildWorkBuffer dirty preservation', function () {

    const makeMockSplat = (allocId, intervalAllocIds, parentPlacement, placement, resourceId = 1) => {
        const node = new GraphNode();
        const splat = {
            allocId,
            intervalAllocIds,
            node,
            resource: { id: resourceId, format: { extraStreamsVersion: 0 } },
            previousWorldTransform: new Mat4(),
            _lastDirtyVersion: -1,
            _lastFormatVersion: -1,
            movedLastUpdate: false,
            _getDirtySource: () => parentPlacement,
            _getDirtyVersion: () => parentPlacement.dirtyVersion + placement.dirtyVersion,
            update() {
                const wm = this.node.getWorldTransform();
                const moved = !this.previousWorldTransform.equals(wm);
                if (moved) this.previousWorldTransform.copy(wm);
                this.movedLastUpdate = moved;
                let dirty = moved;
                const dv = this._getDirtyVersion();
                if (this._lastDirtyVersion !== dv) {
                    this._lastDirtyVersion = dv;
                    dirty = true;
                }
                const fv = this.resource.format.extraStreamsVersion;
                if (this._lastFormatVersion !== fv) {
                    this._lastFormatVersion = fv;
                    dirty = true;
                }
                return dirty;
            }
        };
        return splat;
    };

    const makeRebuildWorld = () => {
        const rendered = [];
        const world = Object.create(GSplatWorld.prototype);
        world._gsplat = { colorUpdateAngle: 0, cooldownTicks: 0 };
        world._colorViewForward = new Vec3();
        world._lastColorUpdateCameraPos = new Vec3();
        world._allocationMap = new Map([[101, {}], [102, {}], [201, {}]]);
        world._bakedStates = new Map();
        world._bufferCopyUploaded = 0;
        world._bufferCopyTotal = 0;
        world.getDebugColors = () => undefined;
        world._workBuffer = {
            textureSize: 64,
            resize(size) {
                this.textureSize = size;
            },
            render(splats, _camera, _colors, changedAllocIds) {
                rendered.push({
                    allocIds: splats.map(s => s.allocId),
                    changedIds: changedAllocIds ? [...changedAllocIds] : null
                });
            }
        };
        return { world, rendered };
    };

    it('re-renders existing placements whose parent or own dirtyVersion bumped across a partial world-state rebuild', function () {
        const camera = new GraphNode();
        camera.camera = { projection: PROJECTION_PERSPECTIVE };
        const parent = { dirtyVersion: 1, workBufferUpdate: WORKBUFFER_UPDATE_AUTO };
        const placeA = { dirtyVersion: 0 };
        const placeB = { dirtyVersion: 0 };
        const { world, rendered } = makeRebuildWorld();

        // State 1 (full rebuild): bake placement A at dirtyVersion=1.
        const splatA1 = makeMockSplat(10, [101, 102], parent, placeA);
        world.rebuildWorkBuffer({
            textureSize: 64,
            fullRebuild: true,
            splats: [splatA1],
            needsUpload: [splatA1],
            needsUploadIds: new Set([101, 102]),
            pendingReleases: []
        }, 100, false, camera, false);
        expect(rendered).to.have.lengthOf(1);
        expect(rendered[0].allocIds).to.deep.equal([10]);

        // State 2 (partial rebuild — new unit B arrives with NO paint/dirty change on A):
        // ONLY unit B must be uploaded.
        const splatA2 = makeMockSplat(10, [101, 102], parent, placeA);
        const splatB2 = makeMockSplat(20, [201], parent, placeB);
        world.rebuildWorkBuffer({
            textureSize: 64,
            fullRebuild: false,
            splats: [splatA2, splatB2],
            needsUpload: [splatB2],
            needsUploadIds: new Set([201]),
            pendingReleases: []
        }, 200, false, camera, false);
        expect(rendered).to.have.lengthOf(2);
        expect(rendered[1].allocIds).to.deep.equal([20]);
        expect(rendered[1].changedIds).to.deep.equal([201]);

        // Now paint/dimming changes (parent.dirtyVersion++) AT THE SAME TIME unit C lands in a partial rebuild.
        // Neither A nor B may have their dirty bump swallowed!
        parent.dirtyVersion += 1;
        const placeC = { dirtyVersion: 0 };
        const splatA3 = makeMockSplat(10, [101, 102], parent, placeA);
        const splatB3 = makeMockSplat(20, [201], parent, placeB);
        const splatC3 = makeMockSplat(30, [301], parent, placeC);
        world.rebuildWorkBuffer({
            textureSize: 64,
            fullRebuild: false,
            splats: [splatA3, splatB3, splatC3],
            needsUpload: [splatC3],
            needsUploadIds: new Set([301]),
            pendingReleases: []
        }, 300, false, camera, false);
        expect(rendered).to.have.lengthOf(3);
        expect(rendered[2].allocIds).to.have.members([10, 20, 30]);
        expect(rendered[2].changedIds).to.have.members([101, 102, 201, 301]);

        // Single-placement dirty (chunk selection changed only in placement A) during partial rebuild of C:
        // uploads A and C, skips clean B.
        placeA.dirtyVersion += 1;
        const splatA4 = makeMockSplat(10, [101, 102], parent, placeA);
        const splatB4 = makeMockSplat(20, [201], parent, placeB);
        const splatC4 = makeMockSplat(30, [301], parent, placeC);
        world.rebuildWorkBuffer({
            textureSize: 64,
            fullRebuild: false,
            splats: [splatA4, splatB4, splatC4],
            needsUpload: [splatC4],
            needsUploadIds: new Set([301]),
            pendingReleases: []
        }, 300, false, camera, false);
        expect(rendered).to.have.lengthOf(4);
        expect(rendered[3].allocIds).to.have.members([10, 30]);
        expect(rendered[3].changedIds).to.have.members([101, 102, 301]);
    });
});
