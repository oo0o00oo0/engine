import { expect } from 'chai';

import { GSplatSortBinWeights } from '../../../src/scene/gsplat-unified/gsplat-sort-bin-weights.js';
import { UnifiedSortWorker } from '../../../src/scene/gsplat-unified/gsplat-unified-sort-worker.js';

describe('UnifiedSortWorker', function () {

    // The worker's creator injects the bin weights class into the worker's scope as source text
    before(function () {
        globalThis.GSplatSortBinWeights = GSplatSortBinWeights;
    });

    after(function () {
        delete globalThis.GSplatSortBinWeights;
    });

    // Sorts one placement of splats at the given positions for a camera at the origin looking down
    // -Z, and returns the splat indices in draw order (back to front).
    const sort = (positions, { radialSorting, nearClip = 0.01, logDepthKeys = false }) => {
        let listener = null;
        let result = null;
        UnifiedSortWorker({
            addEventListener: (type, fn) => {
                listener = fn;
            },
            postMessage: (message) => {
                result = message;
            }
        });

        const centers = new Float32Array(positions.flat());
        const min = [0, 1, 2].map(axis => Math.min(...positions.map(p => p[axis])));
        const max = [0, 1, 2].map(axis => Math.max(...positions.map(p => p[axis])));

        listener({ data: { command: 'addCenters', id: 1, centers: centers.buffer } });
        listener({ data: { command: 'intervals', ids: [1], pixelOffsets: [[0]], intervals: [[]], totalActiveSplats: positions.length, version: 1 } });
        listener({
            data: {
                command: 'sort',
                // the directional sort runs along the camera's +Z, which points backwards
                sortParams: [{
                    transformedPosition: { x: 0, y: 0, z: 0 },
                    transformedDirection: { x: 0, y: 0, z: 1 },
                    offset: 0,
                    scale: 1,
                    aabbMin: min,
                    aabbMax: max
                }],
                radialSorting,
                nearClip,
                logDepthKeys,
                order: new Uint32Array(positions.length).buffer
            }
        });

        return Array.from(new Uint32Array(result.order));
    };

    describe('radial sort', function () {

        it('draws farther splats first', function () {
            const order = sort([[0, 0, 2], [0, 3, 0], [1, 0, 0], [0, 0, -4]], { radialSorting: true });
            expect(order).to.deep.equal([3, 1, 0, 2]);
        });

        it('keeps nearby splats in order when a stray splat is very far away', function () {
            // the farther of the two nearby splats comes first in the input, which is the order
            // splats sharing one sort key would be drawn in reverse of
            const order = sort([[0, 0, 2.2], [0, 0, 2], [0, 0, 1e6]], { radialSorting: true });
            expect(order).to.deep.equal([2, 0, 1]);
        });

        it('keeps splats closer than the near clip in order, as they are drawn too', function () {
            const order = sort([[0, 0, 0.08], [0, 0, 0.04], [0, 0, 10]], { radialSorting: true, nearClip: 0.1 });
            expect(order).to.deep.equal([2, 0, 1]);
        });

        it('keeps a small scene far from the camera in order', function () {
            // few splats would give few keys, spread over every doubling out from inside the near clip
            const order = sort([[0, 0, 100.5], [0, 0, 100], [0, 0, 101]], { radialSorting: true, nearClip: 0.1 });
            expect(order).to.deep.equal([2, 0, 1]);
        });
    });

    describe('depth sort', function () {

        it('draws deeper splats first', function () {
            const order = sort([[0, 0, -2], [3, 0, -3], [0, 1, -1], [0, 0, -4]], { radialSorting: false, logDepthKeys: true });
            expect(order).to.deep.equal([3, 1, 0, 2]);
        });

        it('keeps nearby splats in order when a stray splat is very far away', function () {
            const order = sort([[0, 0, -2.2], [0, 0, -2], [0, 0, -1e6]], { radialSorting: false, logDepthKeys: true });
            expect(order).to.deep.equal([2, 0, 1]);
        });

        it('keeps splats closer than the near clip in order, as they are drawn too', function () {
            const order = sort([[0, 0, -0.08], [0, 0, -0.04], [0, 0, -10]], { radialSorting: false, logDepthKeys: true, nearClip: 0.1 });
            expect(order).to.deep.equal([2, 0, 1]);
        });

        it('keeps a small scene far from the camera in order', function () {
            const order = sort([[0, 0, -100.5], [0, 0, -100], [0, 0, -101]], { radialSorting: false, logDepthKeys: true, nearClip: 0.1 });
            expect(order).to.deep.equal([2, 0, 1]);
        });

        it('draws splats behind the camera after those in front of it, in the order of their depth', function () {
            // a shader can move splats from behind the camera into view: here a modifier that moves
            // every center by -2 along Z would show the two behind it at depths 1.5 and 1. The
            // nearer of them comes first in the input, which splats sharing a key draw in reverse of
            const order = sort([[0, 0, -2], [0, 0, 0.5], [0, 0, -1], [0, 0, 1]], { radialSorting: false, logDepthKeys: true });
            expect(order).to.deep.equal([0, 2, 1, 3]);
        });

        it('orders splats behind an orthographic camera by their depth bins', function () {
            const order = sort([[0, 0, 2], [0, 0, -3], [0, 0, 1], [0, 0, -1]], { radialSorting: false, logDepthKeys: false });
            expect(order).to.deep.equal([1, 3, 2, 0]);
        });
    });

    describe('packed sort params', function () {

        // Sorts placements of splats with the given params, and returns the work-buffer indices in
        // draw order. Each placement's centers are its own resource.
        const sortPlacements = (placements, sortParams, { radialSorting, logDepthKeys }) => {
            let listener = null;
            let result = null;
            UnifiedSortWorker({
                addEventListener: (type, fn) => {
                    listener = fn;
                },
                postMessage: (message) => {
                    result = message;
                }
            });

            let total = 0;
            placements.forEach((centers, i) => {
                listener({ data: { command: 'addCenters', id: i, centers: new Float32Array(centers).buffer } });
            });
            const pixelOffsets = placements.map((centers) => {
                const offset = total;
                total += centers.length / 3;
                return [offset];
            });
            listener({ data: { command: 'intervals', ids: placements.map((c, i) => i), pixelOffsets, intervals: placements.map(() => []), totalActiveSplats: total, version: 1 } });
            listener({ data: { command: 'sort', sortParams, radialSorting, nearClip: 0.1, logDepthKeys, order: new Uint32Array(total).buffer } });
            return Array.from(new Uint32Array(result.order));
        };

        // 100 deterministic centers per placement, in [-5, 5)
        let seed = 1;
        const random = () => {
            seed = (seed * 1664525 + 1013904223) >>> 0;
            return seed / 2 ** 32 * 10 - 5;
        };
        const placements = [0, 1, 2].map(() => Array.from({ length: 300 }, random));
        const aabbOf = (centers) => {
            const min = [0, 1, 2].map(axis => Math.min(...centers.filter((v, i) => i % 3 === axis)));
            const max = [0, 1, 2].map(axis => Math.max(...centers.filter((v, i) => i % 3 === axis)));
            return { min, max };
        };

        // two nodes' views of the camera, as GSplatManager#sortCpu computes them
        const nodes = [
            { dx: 0.12, dy: -0.31, dz: 0.94, px: 0.7, py: -1.3, pz: 9.1, offset: -6.25, scale: 1.5 },
            { dx: -0.6, dy: 0.08, dz: 0.79, px: -2.2, py: 0.4, pz: 7.3, offset: -3.5, scale: 0.75 }
        ];
        const legacyOf = (node, { min, max }) => ({
            transformedDirection: { x: node.dx, y: node.dy, z: node.dz },
            transformedPosition: { x: node.px, y: node.py, z: node.pz },
            offset: node.offset,
            scale: node.scale,
            aabbMin: min,
            aabbMax: max
        });

        for (const [mode, options] of [
            ['radial', { radialSorting: true, logDepthKeys: false }],
            ['perspective log-depth', { radialSorting: false, logDepthKeys: true }],
            ['orthographic linear', { radialSorting: false, logDepthKeys: false }]
        ]) {
            for (const nodeIndices of [null, Uint32Array.of(0, 1, 0)]) {
                it(`sorts as per-placement params do (${mode}, ${nodeIndices ? 'two nodes' : 'one node'})`, function () {
                    const aabbs = new Float64Array(placements.length * 6);
                    const legacy = placements.map((centers, i) => {
                        const box = aabbOf(centers);
                        aabbs.set([...box.min, ...box.max], i * 6);
                        return legacyOf(nodes[nodeIndices ? nodeIndices[i] : 0], box);
                    });
                    const packed = { nodeTransforms: nodeIndices ? nodes : [nodes[0]], aabbs, nodeIndices };

                    const order = sortPlacements(placements, packed, options);
                    expect(order).to.deep.equal(sortPlacements(placements, legacy, options));
                    expect(new Set(order).size).to.equal(300);

                    // back to front under each placement's own node: radial distances fall, and
                    // distances along the camera's +Z rise, within the keys' precision
                    const distances = order.map((index) => {
                        const p = Math.floor(index / 100);
                        const [x, y, z] = placements[p].slice((index % 100) * 3, (index % 100) * 3 + 3);
                        const t = nodes[nodeIndices ? nodeIndices[p] : 0];
                        return options.radialSorting ?
                            -Math.hypot(x - t.px, y - t.py, z - t.pz) * t.scale :
                            (x * t.dx + y * t.dy + z * t.dz) * t.scale + t.offset;
                    });
                    const tolerance = 0.02 * (Math.max(...distances) - Math.min(...distances));
                    distances.slice(1).forEach((d, i) => expect(d).to.be.at.least(distances[i] - tolerance));
                });
            }
        }
    });
});
