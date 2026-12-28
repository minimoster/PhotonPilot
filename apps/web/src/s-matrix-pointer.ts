import { nearestSMatrixPoint, type SMatrixPoint } from './lab-data';

export function sMatrixPointAtPointer(
  event: { currentTarget: SVGSVGElement; clientX: number; clientY: number },
  primaryPoints: readonly SMatrixPoint[],
  axis: { left: number; right: number; plotWidth: number; lowX: number; highX: number },
) {
  const { left, right, plotWidth, lowX, highX } = axis;
  const innerWidth = plotWidth - left - right;
  if (!primaryPoints.length) return;
  const screen = event.currentTarget.getScreenCTM?.();
  if (!screen || innerWidth <= 0) return;
  const { x: px } = new DOMPoint(event.clientX, event.clientY).matrixTransform(screen.inverse());
  // Allow subpixel rounding at the two SVG boundaries. Singular inverses yield NaN.
  if (!Number.isFinite(px) || px < left - 1e-4 || px > plotWidth - right + 1e-4) return;
  const t = Math.max(0, Math.min(1, (px - left) / innerWidth));
  return nearestSMatrixPoint(primaryPoints, lowX * (1 - t) + highX * t);
}
