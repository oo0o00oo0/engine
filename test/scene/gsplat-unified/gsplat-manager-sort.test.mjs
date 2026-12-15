import { expect } from 'chai';

import { Vec3 } from '../../../src/core/math/vec3.js';
import { BoundingBox } from '../../../src/core/shape/bounding-box.js';
import { PROJECTION_ORTHOGRAPHIC, PROJECTION_PERSPECTIVE } from '../../../src/scene/constants.js';
import { GraphNode } from '../../../src/scene/graph-node.js';
import { GSplatManager } from '../../../src/scene/gsplat-unified/gsplat-manager.js';
import { GSplatUnifiedSorter } from '../../../src/scene/gsplat-unified/gsplat-unified-sorter.js';

describe('GSplatManager#testCameraMovedForSort', function () {

    // A manager whose last CPU sort was taken from the camera's current pose and sort mode, with
    // only the properties the test reads.
    const makeManager = ({ radialSorting = false, projection = PROJECTION_PERSPECTIVE, fisheye = 0 } = {}) => {
        const cameraNode = new GraphNode();
        cameraNode.camera = { projection };
        cameraNode.setPosition(1, 2, 3);
        cameraNode.setEulerAngles(10, 20, 0);

        const manager = Object.create(GSplatManager.prototype);
        manager.gsplat = { radialSorting, fisheye };
        manager.cameraNode = cameraNode;
        manager.lastSortCameraPos = cameraNode.getPosition().clone();
        manager.lastSortCameraFwd = cameraNode.forward.clone();
        manager.lastSortKeyMode = manager._sortKeyMode();
        return manager;
    };

    const move = (manager) => {
        manager.cameraNode.setPosition(new Vec3(1, 2, 3).add(new Vec3(0.5, 0, 0)));
    };

    const turn = (manager) => {
        manager.cameraNode.setEulerAngles(10, 25, 0);
    };

    it('does not re-sort a camera that has not changed', function () {
        expect(makeManager().testCameraMovedForSort()).to.equal(false);
        expect(makeManager({ radialSorting: true }).testCameraMovedForSort()).to.equal(false);
    });

    it('re-sorts a radial sort on a move but not on a turn', function () {
        const moved = makeManager({ radialSorting: true });
        move(moved);
        expect(moved.testCameraMovedForSort()).to.equal(true);

        const turned = makeManager({ radialSorting: true });
        turn(turned);
        expect(turned.testCameraMovedForSort()).to.equal(false);
    });

    it('re-sorts a perspective depth sort on a move and on a turn', function () {
        const moved = makeManager();
        move(moved);
        expect(moved.testCameraMovedForSort()).to.equal(true);

        const turned = makeManager();
        turn(turned);
        expect(turned.testCameraMovedForSort()).to.equal(true);
    });

    it('re-sorts an orthographic or fisheye depth sort on a turn only', function () {
        for (const options of [{ projection: PROJECTION_ORTHOGRAPHIC }, { fisheye: 1 }]) {
            const moved = makeManager(options);
            move(moved);
            expect(moved.testCameraMovedForSort()).to.equal(false);

            const turned = makeManager(options);
            turn(turned);
            expect(turned.testCameraMovedForSort()).to.equal(true);
        }
    });

    it('re-sorts a still camera when its projection or sort mode changes', function () {
        const orthographic = makeManager();
        orthographic.cameraNode.camera.projection = PROJECTION_ORTHOGRAPHIC;
        expect(orthographic.testCameraMovedForSort()).to.equal(true);

        const fisheye = makeManager();
        fisheye.gsplat.fisheye = 1;
        expect(fisheye.testCameraMovedForSort()).to.equal(true);

        const radial = makeManager();
        radial.gsplat.radialSorting = true;
        expect(radial.testCameraMovedForSort()).to.equal(true);
    });
});

describe('GSplatUnifiedSorter#setSortParams', function () {

    // A sorter whose worker only counts the jobs posted to it.
    const makeSorter = () => {
        const sorter = Object.create(GSplatUnifiedSorter.prototype);
        sorter.posted = 0;
        sorter.worker = {
            postMessage: (message, transfer) => {
                sorter.posted++;
                sorter.transfer = transfer;
            }
        };
        sorter.bufferLength = 4;
        sorter.availableOrderData = [];
        sorter.jobsInFlight = 0;
        sorter.hasNewVersion = false;
        return sorter;
    };

    it('reports whether it sent the job, so a turned away sort can be asked for again', function () {
        const sorter = makeSorter();
        const params = { nodeTransforms: [], aabbs: new Float64Array(0), nodeIndices: null };
        expect(sorter.setSortParams(params, false, 0.1, true)).to.equal(true);

        // a job of this version is in flight
        expect(sorter.setSortParams(params, false, 0.1, true)).to.equal(false);
        expect(sorter.posted).to.equal(1);

        // the job returned
        sorter.jobsInFlight = 0;
        expect(sorter.setSortParams(params, false, 0.1, true)).to.equal(true);
        expect(sorter.posted).to.equal(2);
    });

    it('transfers the packed params\' arrays to the worker with the order', function () {
        const sorter = makeSorter();
        const aabbs = new Float64Array(12);
        const nodeIndices = new Uint32Array(2);
        sorter.setSortParams({ nodeTransforms: [{}, {}], aabbs, nodeIndices }, false, 0.1, true);
        expect(sorter.transfer.slice(1)).to.deep.equal([aabbs.buffer, nodeIndices.buffer]);

        sorter.jobsInFlight = 0;
        const single = new Float64Array(6);
        sorter.setSortParams({ nodeTransforms: [{}], aabbs: single, nodeIndices: null }, false, 0.1, true);
        expect(sorter.transfer.slice(1)).to.deep.equal([single.buffer]);
    });
});

describe('GSplatManager#sortCpu', function () {

    // Sorts splats placed by the given nodes, and returns the params sent to the sorter and the
    // number of world transforms read per node.
    const sortCpu = (splatNodes, radialSorting) => {
        const reads = new Map();
        for (const node of new Set(splatNodes)) {
            const getWorldTransform = node.getWorldTransform.bind(node);
            node.getWorldTransform = () => {
                reads.set(node, (reads.get(node) ?? 0) + 1);
                return getWorldTransform();
            };
        }
        const cameraNode = new GraphNode();
        cameraNode.camera = { projection: PROJECTION_PERSPECTIVE, nearClip: 0.1 };
        cameraNode.setPosition(1, 2, 3);
        cameraNode.setEulerAngles(10, 20, 0);

        let sent = null;
        const manager = Object.create(GSplatManager.prototype);
        manager.gsplat = { radialSorting, fisheye: 0 };
        manager.cameraNode = cameraNode;
        manager.cpuSorter = {
            setSortParams: (...args) => {
                sent = args;
                return true;
            }
        };
        const splats = splatNodes.map((node, i) => ({ node, aabb: new BoundingBox(new Vec3(i, 0.1, -0.3), new Vec3(0.7, 1 / 3, 2)) }));
        expect(manager.sortCpu({ splats })).to.equal(true);
        return { params: sent[0], reads, splats, cameraNode };
    };

    const makeNode = (x) => {
        const node = new GraphNode();
        node.setPosition(x, 0, -4);
        node.setEulerAngles(0, 30 * x, 0);
        node.setLocalScale(2, 2, 2);
        return node;
    };

    it('reads each node\'s transform once and packs the AABBs as exact doubles', function () {
        const node = makeNode(1);
        const { params, reads, splats, cameraNode } = sortCpu([node, node, node], true);

        expect(reads.get(node)).to.equal(1);
        expect(params.nodeIndices).to.equal(null);
        expect(params.nodeTransforms).to.have.lengthOf(1);
        const model = node.getWorldTransform();
        const camera = model.clone().invert().transformPoint(cameraNode.getPosition());
        const scale = model.getX(new Vec3()).length();
        expect(params.nodeTransforms[0]).to.include({ px: camera.x, py: camera.y, pz: camera.z, scale });

        expect(params.aabbs).to.be.an.instanceOf(Float64Array);
        expect(Array.from(params.aabbs)).to.deep.equal(splats.flatMap(({ aabb }) => {
            const min = aabb.getMin();
            const max = aabb.getMax();
            return [min.x, min.y, min.z, max.x, max.y, max.z];
        }));
    });

    it('indexes the transforms of splats placed by several nodes', function () {
        const a = makeNode(1);
        const b = makeNode(2);
        const { params, reads } = sortCpu([a, b, a, b, b], false);

        expect(reads.get(a)).to.equal(1);
        expect(reads.get(b)).to.equal(1);
        expect(params.nodeTransforms).to.have.lengthOf(2);
        expect(params.nodeIndices).to.deep.equal(Uint32Array.of(0, 1, 0, 1, 1));

        // the next sort reads them again
        expect(sortCpu([a], false).params.nodeTransforms).to.have.lengthOf(1);
    });
});
