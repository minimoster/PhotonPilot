// Run in Chrome on the mounted S-matrix plot with uniform 1500–1600 nm samples
// (101 or 10001). Include 390×844 so the centered viewBox has horizontal gutters.
(async () => {
  const axis = document.querySelector('.ec-axis-border');
  const svg = axis.ownerSVGElement;
  const slider = document.querySelector('.ec-scrubber input');
  const max = Number(slider.max);
  const box = axis.getBoundingClientRect();
  const samples = [];
  for (const fraction of [0.25, 0.75, 0.5, 0, 1, -0.02, 1.02]) {
    const previous = slider.valueAsNumber;
    const move = new PointerEvent('pointermove', {
      bubbles: true, clientX: box.left + fraction * box.width, clientY: box.top + box.height / 2,
    });
    svg.dispatchEvent(move);
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const offset = (move.clientX - box.left) / box.width;
    const expected = offset < 0 || offset > 1 ? previous : Math.round(offset * max);
    const wavelength = (1500 + 100 * expected / max).toFixed(2);
    const x = axis.x.baseVal.value + axis.width.baseVal.value * expected / max;
    const cursor = svg.querySelector('.ec-cursor-line');
    const dot = svg.querySelector('.ec-sample-dot');
    if (slider.valueAsNumber !== expected ||
        !document.querySelector('.ec-readout strong').innerText.includes(wavelength) ||
        Math.abs(cursor.x1.baseVal.value - x) > 0.01 || Math.abs(dot.cx.baseVal.value - x) > 0.01) {
      throw Error('At ' + fraction + ' expected index ' + expected + ', got ' + slider.value);
    }
    samples.push(wavelength);
  }
  return samples;
})();
