// The baseline reads only the public board: it never reads a task seed or hidden traffic.
const moves = new Map([['cut-2', -2], ['cut-1', -1], ['hold', 0], ['add-1', 1], ['add-2', 2]]);

export function act({ observation: o, legal }) {
  const need = o.neutral - o.instrument;
  const toward = () => legal.map(({ id }) => id).filter((id) => moves.has(id))
    .reduce((best, id) => Math.abs(need - moves.get(id)) < Math.abs(need - moves.get(best)) ? id : best, 'hold');
  if (o.mode === 'split') return o.idle > o.idleCap * 0.75 ? 'go-share' : toward();
  if (o.mix >= 0.55 && Math.abs(o.landed - o.neutral) <= o.idleCap * 0.8) return 'go-split';
  return toward();
}
