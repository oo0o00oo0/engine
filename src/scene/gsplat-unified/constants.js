// Shared constants for the gsplat-unified module.

/** Minimum alpha treated as visible; matches historical 1/255 shader floor. */
export const ALPHA_VISIBILITY_THRESHOLD = 1.0 / 255.0;

/**
 * Default number of splats across all GSplats in the scene, used by
 * {@link GSplatParams#splatBudget}.
 * @type {number}
 */
export const SPLAT_BUDGET_DEFAULT = 1000000;

/**
 * The forms a gsplat unit can render in, ordered from lightest to richest. Each form renders
 * from its prefix of component textures alone: points of uniform size without geometry (`scales`,
 * `quats`), uniform colour without `sh0`, and no view-dependent harmonics without `shN`.
 */
export const GSPLAT_FORM_NONE = 0;
export const GSPLAT_FORM_POINTS = 1;
export const GSPLAT_FORM_POINTS_COLOR = 2;
export const GSPLAT_FORM_NO_SH = 3;
export const GSPLAT_FORM_FULL = 4;
