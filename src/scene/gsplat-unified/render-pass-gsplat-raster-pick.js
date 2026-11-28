import { DebugGraphics } from '../../platform/graphics/debug-graphics.js';
import { BlendState } from '../../platform/graphics/blend-state.js';
import { UNIFORMTYPE_MAT4 } from '../../platform/graphics/constants.js';
import { RenderPass } from '../../platform/graphics/render-pass.js';
import { UniformBufferFormat, UniformFormat } from '../../platform/graphics/uniform-buffer-format.js';
import { SHADER_PICK } from '../constants.js';

/**
 * @import { Camera } from '../camera.js'
 * @import { ForwardRenderer } from '../renderer/forward-renderer.js'
 * @import { GraphicsDevice } from '../../platform/graphics/graphics-device.js'
 * @import { MeshInstance } from '../mesh-instance.js'
 */

const _meshInstances = [];

/**
 * Immediate render pass that draws a single gsplat render-address pick mesh instance into an
 * offscreen RGBA8 target via {@link ForwardRenderer#renderForwardLayer} with {@link SHADER_PICK}.
 * Mirrors {@link RenderPassPicker}'s minimal view uniform format and executes directly via
 * {@link RenderPass#render} so a readback right after returns this pass's result.
 *
 * @ignore
 */
class RenderPassGSplatRasterPick extends RenderPass {
    /** @type {BlendState} */
    blendState = BlendState.NOBLEND;

    /** @type {Camera|null} */
    camera = null;

    /** @type {MeshInstance|null} */
    meshInstance = null;

    /** @type {UniformBufferFormat|null} */
    _viewUniformFormat = null;

    /**
     * @param {GraphicsDevice} device - The graphics device.
     * @param {ForwardRenderer} renderer - The forward renderer used to draw the pick mesh instance.
     */
    constructor(device, renderer) {
        super(device);
        this.renderer = renderer;
    }

    getViewUniformFormat() {
        if (!this._viewUniformFormat) {
            this._viewUniformFormat = new UniformBufferFormat(this.device, [
                new UniformFormat('matrix_viewProjection', UNIFORMTYPE_MAT4),
                new UniformFormat('matrix_view', UNIFORMTYPE_MAT4)
            ], { pack: true });
        }
        return this._viewUniformFormat;
    }

    /**
     * @param {Camera} camera - The internal Camera to pick from.
     * @param {MeshInstance} meshInstance - The render-address pick mesh instance to draw.
     */
    update(camera, meshInstance) {
        this.camera = camera;
        this.meshInstance = meshInstance;
    }

    execute() {
        const device = this.device;
        const { renderer, camera, meshInstance, renderTarget } = this;
        if (!camera || !meshInstance) return;

        DebugGraphics.pushGpuMarker(device, 'GSplatRasterPick');

        _meshInstances.push(meshInstance);
        renderer.renderForwardLayer(camera, renderTarget, null, false, SHADER_PICK, {
            meshInstances: _meshInstances,
            viewUniformFormat: this.getViewUniformFormat(),
            drawCallback: () => device.setBlendState(this.blendState)
        });
        _meshInstances.length = 0;

        DebugGraphics.popGpuMarker(device);
    }
}

export { RenderPassGSplatRasterPick };
