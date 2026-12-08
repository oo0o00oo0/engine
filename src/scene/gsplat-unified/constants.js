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
 * The span of load priorities one load band of a plan takes: a file's load priority is its band
 * times this, plus a rank below it. See GSplatOctreeInstance#requestFile.
 * @type {number}
 */
export const GSPLAT_LOAD_BAND = 4;

/**
 * The forms a gsplat file loads in. A form is how many of the file's parts are fetched, in the
 * order positions, colour, shape (rotations and scales), harmonics: a form draws from its parts
 * alone, as points of one size without the shape and in one colour without the colour.
 */
export const GSPLAT_FORM_POINTS = 1;
export const GSPLAT_FORM_POINTS_COLOR = 2;
export const GSPLAT_FORM_NO_SH = 3;
export const GSPLAT_FORM_FULL = 4;
