import assert from 'node:assert/strict';
import test, { after } from 'node:test';
import { sMatrixPointAtPointer } from '../src/s-matrix-pointer';

const points = Array.from({ length: 101 }, (_, i) => ({
  wavelength_nm: 1500 + i, real: 1, imag: 0, power: 1, mag_db: 0,
  phase_rad: 0, unwrapped_phase_rad: 0, group_delay_ps: null,
}));
const axis = { left: 58, right: 18, plotWidth: 280, lowX: 1500, highX: 1600 };

// Stub only the SVG geometry APIs. The inverse maps CSS pixels to SVG units.
const originalPoint = Object.getOwnPropertyDescriptor(globalThis, 'DOMPoint');
Object.defineProperty(globalThis, 'DOMPoint', {
  configurable: true,
  value: class {
    constructor(readonly x: number) {}
    matrixTransform(matrix: DOMMatrix) {
      return { x: this.x * matrix.a + matrix.e };
    }
  },
});
after(() => {
  if (originalPoint) Object.defineProperty(globalThis, 'DOMPoint', originalPoint);
  else Reflect.deleteProperty(globalThis, 'DOMPoint');
});

function pointer(clientX: number, width = 200, inverseScale = 2, origin = 40) {
  const currentTarget = {
    getBoundingClientRect: () => ({ left: 10, width }),
    getScreenCTM: () => ({
      inverse: () => ({ a: inverseScale, e: -origin * inverseScale }),
    }),
  } as unknown as SVGSVGElement;
  return { currentTarget, clientX, clientY: 50 };
}

test('S-matrix pointer uses the centered narrow axis, excluding SVG gutters', () => {
  // A 280-unit viewBox at half scale occupies [40, 180] inside [10, 210].
  // The rendered axis spans [69, 171] CSS pixels.
  for (const [x, index] of [[94.5, 25], [145.5, 75], [69, 0], [171, 100]]) {
    assert.equal(sMatrixPointAtPointer(pointer(x), points, axis)?.wavelength_nm, 1500 + index);
  }
  for (const x of [20, 68, 172, 200]) {
    assert.equal(sMatrixPointAtPointer(pointer(x), points, axis), undefined);
  }
});

test('S-matrix pointer selects desktop samples without gutters', () => {
  const desktop = { ...axis, plotWidth: 876 }; // screen axis [68, 868]
  for (const [x, index] of [[68, 0], [268, 25], [668, 75], [868, 100]]) {
    assert.equal(sMatrixPointAtPointer(pointer(x, 876, 1, 10), points, desktop), points[index]);
  }
});

test('S-matrix pointer ignores empty samples, collapsed axes and missing or singular transforms', () => {
  const event = pointer(120);
  assert.equal(sMatrixPointAtPointer(event, [], axis), undefined);
  assert.equal(sMatrixPointAtPointer(event, points, { ...axis, plotWidth: 76 }), undefined);
  assert.equal(sMatrixPointAtPointer(pointer(120, 200, NaN), points, axis), undefined);
  event.currentTarget.getScreenCTM = () => null;
  assert.equal(sMatrixPointAtPointer(event, points, axis), undefined);
});
