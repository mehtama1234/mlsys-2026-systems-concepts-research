// Split or Share rules. Config mirrors game/data/rules.json; model is authored in relative units.
(() => {
  const config = {"version": 2, "domain": "llm-serving-prefill-decode", "defaultTier": 2, "instrument": {"min": 0, "max": 12, "start": 6}, "dynamics": {"target": 20, "lag": [{"turns": 2, "weight": 0.5}, {"turns": 3, "weight": 0.5}], "reviewTurns": 3, "backlogPersistence": 0.6, "backlogGain": 0.5, "startBacklog": 0.8, "strainBase": 1.0, "strainPerReader": 0.28, "strainMixOffset": 0.4, "sharedStrain": 1.0, "sharedClash": 6.0, "patience": 4}, "crisis": {"highReading": 6.5, "strainMargin": 1.5}, "tiers": [{"periods": 8, "swing": 0.5, "tolerance": 2.6, "strainCap": 5.2, "idleCap": 3.6, "startPressure": 0.8}, {"periods": 12, "swing": 1.0, "tolerance": 2.3, "strainCap": 5.0, "idleCap": 3.4, "startPressure": 1.2}, {"periods": 16, "swing": 1.0, "tolerance": 2.0, "strainCap": 4.6, "idleCap": 3.2, "startPressure": 1.5}, {"periods": 16, "swing": 1.2, "tolerance": 1.6, "strainCap": 4.4, "idleCap": 2.8, "startPressure": 1.8}], "phases": ["opening", "burst", "rush", "handover"], "mix": {"open": 0.65, "background": 0.04, "events": [{"id": "long-answers", "at": 0.36, "jitter": 1, "mix": 0.2, "tail": {"id": "long-answers-hold"}}, {"id": "long-prompts", "at": 0.6, "jitter": 1, "mix": 0.82, "tail": {"id": "long-prompts-hold"}}, {"id": "short-prompts", "at": 0.83, "jitter": 1, "mix": 0.3}]}};
  // Split or Share model. Relative units only: the sources give no figures (see design/knowledge.json).
  const { instrument, dynamics: D, crisis, tiers, mix, phases } = config;
  const moves = { 'cut-2': -2, 'cut-1': -1, hold: 0, 'add-1': 1, 'add-2': 2 };
  const modes = { 'go-share': 'share', 'go-split': 'split' };
  const memory = Math.max(...D.lag.map(({ turns }) => turns)) + 1;
  const round2 = (v) => Math.round(v * 100) / 100;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const ideal = (m) => round2(instrument.max * m);

  // K4: a role change reaches the pool only after its drain and startup delays.
  function landed(settings) {
    return round2(D.lag.reduce((sum, { turns, weight }) => sum + weight * settings.at(-(turns + 1)), 0));
  }
  // Public effect of running one shift in the given mode against traffic mix m.
  function effect(S, m, settings = S.settings, mode = S.mode) {
    if (mode === 'share') return { ready: ideal(m), idle: round2(D.sharedClash * m), strain: D.sharedStrain }; // K1, K5
    const ready = landed(settings);
    return { ready, idle: round2(Math.abs(ready - ideal(m))), // K2, K6
      strain: round2(D.strainBase + D.strainPerReader * ready * (D.strainMixOffset + m)) }; // K3
  }
  function advance(S, m, settings = S.settings, mode = S.mode) {
    const e = effect(S, m, settings, mode);
    const pull = mode === 'share' ? 0 : ideal(m) - e.ready;
    const backlog = round2(D.backlogPersistence * S.backlog + D.backlogGain * pull);
    return { ...e, backlog, reading: round2(D.target + backlog) };
  }
  function forecast(S) {
    let E = { ...S, ...effect(S, S.mix) }; // current mix assumed to continue, no new orders
    for (let i = 0; i < D.reviewTurns; i++) {
      const settings = [...E.settings.slice(1), S.instrument];
      E = { ...E, settings, ...advance({ ...E }, S.mix, settings) };
    }
    return { reading: E.reading, strain: E.strain, idle: E.idle };
  }
  function schedule(random, cfg) {
    const n = cfg.periods;
    const regimes = Array.from({ length: n }, () => ({ mix: null, news: null }));
    let previous = 1;
    const events = mix.events;
    let remaining = events.reduce((sum, { tail }) => sum + (tail ? 2 : 1), 0);
    for (const { id, at, jitter, mix: target, tail } of events) {
      const length = tail ? 2 : 1;
      remaining -= length;
      const slot = clamp(Math.round(n * at) + Math.floor(random() * (jitter + 1)), previous + 1, n - remaining - length + 1);
      const level = round2(clamp(mix.open + (target - mix.open) * cfg.swing, 0.1, 0.9));
      regimes[slot - 1] = { mix: level, news: id };
      if (tail) regimes[slot] = { mix: level, news: tail.id };
      previous = slot + length - 1;
    }
    let current = { mix: mix.open, news: 'open' };
    return regimes.map((r, i) => {
      if (r.news) current = { mix: r.mix, news: r.news };
      else if (i > 0 && current.news.endsWith('-hold')) current = { ...current };
      return { mix: round2(clamp(current.mix + (random() - 0.5) * 2 * mix.background, 0.05, 0.95)), news: current.news };
    });
  }
  function fresh(random, difficulty) {
    const cfg = tiers[difficulty];
    const shocks = schedule(random, cfg);
    const S = {
      difficulty, period: 1, periods: cfg.periods, stage: 'decide', mode: 'split',
      tolerance: cfg.tolerance, strainCap: cfg.strainCap, idleCap: cfg.idleCap,
      instrument: instrument.start, settings: Array(memory).fill(instrument.start),
      backlog: round2(D.startBacklog * cfg.startPressure), shocks, mix: shocks[0].mix, news: shocks[0].news,
      ahead: shocks[1]?.news ?? shocks[0].news, orders: [], over: 0, events: [], lastAction: null,
      outcome: null, cause: null, reward: 0, lossSum: 0, idleSum: 0,
    };
    Object.assign(S, advance(S, S.mix, S.settings.slice(), S.mode), { reading: round2(D.target + S.backlog), backlog: S.backlog });
    const e = effect(S, S.mix); S.ready = e.ready; S.idle = e.idle; S.strain = e.strain; S.landed = landed(S.settings);
    S.history = [{ period: 0, reading: S.reading, strain: S.strain, idle: S.idle, instrument: S.instrument, mode: S.mode }];
    return S;
  }
  function actions(S) {
    const opening = S.period === 1; // first shift: single steps only, so the first choice stays small
    const out = Object.entries(moves)
      .filter(([, d]) => (!opening || Math.abs(d) <= 1) && S.instrument + d >= instrument.min && S.instrument + d <= instrument.max)
      .map(([id]) => ({ id, at: id, ...(id === 'hold' && { idle: true }) }));
    out.push({ id: S.mode === 'split' ? 'go-share' : 'go-split', at: S.mode === 'split' ? 'go-share' : 'go-split' });
    return out;
  }
  const loss = (S) => (S.reading - D.target) ** 2 / 4 + S.idle ** 2;
  function end(S, cause) {
    S.outcome = cause === 'balanced' ? 'won' : 'lost';
    S.cause = cause;
    S.events.push({ kind: S.outcome, cause });
    S.reward = round2(S.reward + (S.outcome === 'won' ? 1 : -1));
  }
  function closeout(S) {
    S.review = forecast(S);
    const miss = Math.abs(S.reading - D.target) > Math.abs(S.review.reading - D.target) ? S.reading - D.target : S.review.reading - D.target;
    if (Math.abs(miss) > S.tolerance + 1e-9) return end(S, miss > 0 ? 'high' : 'low');
    if (Math.max(S.strain, S.review.strain) > S.strainCap) return end(S, 'strain');
    if (S.idle > S.idleCap) return end(S, 'idle');
    end(S, 'balanced');
  }
  function observe(S) {
    return {
      period: S.period, periods: S.periods, stage: S.stage, mode: S.mode, instrument: S.instrument,
      ready: S.ready, landed: landed(S.settings), mix: S.mix, reading: S.reading, strain: S.strain, idle: S.idle, news: S.news, ahead: S.ahead,
      pipe: S.orders.map(({ move }) => move), tolerance: S.tolerance, target: D.target, strainCap: S.strainCap,
      idleCap: S.idleCap, neutral: ideal(S.mix), projection: forecast(S),
    };
  }
  function tags(S, { id }) {
    const out = [];
    const want = ideal(S.mix), gap = want - S.instrument;
    const d = moves[id];
    if (S.mode === 'share' && S.mix >= 0.55) out.push(id === 'go-split' ? 'K1:follow' : 'K1:violate');
    if (S.mode === 'split' && Math.abs(gap) >= 2 && d !== undefined) out.push(Math.abs(gap - d) < Math.abs(gap) ? 'K2:follow' : 'K2:violate');
    if (S.mode === 'split' && S.strain > S.strainCap - 0.5 && d !== undefined) out.push(d <= 0 ? 'K3:follow' : 'K3:violate');
    if (d !== undefined && Math.abs(gap) < 1.5 && Math.abs(S.ready - want) >= 2) out.push(d === 0 ? 'K4:follow' : 'K4:violate');
    if (S.mix < 0.45) {
      if (S.mode === 'split' && S.idle > S.idleCap) out.push(id === 'go-share' ? 'K5:follow' : 'K5:violate');
      if (S.mode === 'share' && id === 'go-split') out.push('K5:violate');
    }
    if (S.mode === 'share' && d !== undefined && Math.abs(gap) >= 2) out.push(Math.abs(gap - d) < Math.abs(gap) ? 'K6:follow' : 'K6:violate');
    return out;
  }
  window.GAME_RULES = {
    config, moves, modes, forecast,
    init: (_seed, tools) => fresh(tools.rand, config.defaultTier),
    actions,
    apply(S, { id }) {
      S.reward = 0; S.lastAction = id; S.events = [];
      if (Object.hasOwn(modes, id)) { S.mode = modes[id]; S.events.push({ kind: 'mode', mode: S.mode }); }
      else {
        S.instrument = round2(S.instrument + moves[id]);
        S.orders = [...S.orders, { period: S.period, move: moves[id] }].slice(-memory);
        S.events.push({ kind: 'order', move: moves[id] });
      }
      S.settings = [...S.settings.slice(1), S.instrument];
      const before = loss(S);
      const shock = S.shocks[S.period - 1];
      S.mix = shock.mix; S.news = shock.news;
      Object.assign(S, advance(S, shock.mix));
      S.over = S.idle > S.idleCap ? S.over + 1 : S.over;
      S.idleSum = round2(S.idleSum + S.idle);
      S.lossSum = round2(S.lossSum + loss(S));
      S.reward = round2((before - loss(S)) / 10);
      S.landed = landed(S.settings);
      S.history.push({ period: S.period, reading: S.reading, strain: S.strain, idle: S.idle, instrument: S.instrument, mode: S.mode });
      S.events.push({ kind: 'settled' });
      if (S.reading >= D.target + crisis.highReading) end(S, 'overflow');
      else if (S.strain >= S.strainCap + crisis.strainMargin) end(S, 'shutdown');
      else if (S.over >= D.patience) end(S, 'stranded');
      else if (S.period === S.periods) closeout(S);
      else {
        S.period++;
        const next = S.shocks[S.period - 1];
        S.mix = next.mix; S.news = next.news; S.ahead = S.shocks[S.period]?.news ?? next.news;
        const e = effect(S, next.mix); S.ready = e.ready; S.idle = e.idle; S.strain = e.strain;
      }
    },
    status: (S) => S.outcome ?? 'playing',
    progress(S) {
      if (S.outcome) return Number(S.outcome === 'won');
      const o = forecast(S);
      const miss = Math.max(0, Math.abs(o.reading - D.target) - S.tolerance / 2) ** 2 + Math.max(0, o.idle - S.idleCap) ** 2;
      return 0.4 * (S.period - 1) / S.periods + 0.6 * Math.exp(-miss / 3);
    },
    phase(S) {
      const elapsed = (S.period - 1) / S.periods;
      return phases[elapsed < 0.25 ? 0 : elapsed < 0.5 ? 1 : elapsed < 0.75 ? 2 : 3];
    },
    tags,
    env: {
      observe,
      reward: (S) => S.reward,
      task: ({ difficulty }, random) => ({
        difficulty, draws: Array.from({ length: 1 + 2 * Math.max(...tiers.map(({ periods }) => periods)) + 2 * mix.events.length }, random),
      }),
      setup(S, { spec }) { let i = 0; Object.assign(S, fresh(() => spec.draws[i++], spec.difficulty)); },
      verify(S) {
        if (!S.outcome) return null;
        return { success: S.outcome === 'won', outcome: S.outcome, score: round2(Math.max(0, 100 - S.lossSum)),
          metrics: { reading: S.reading, strain: S.strain, idle: S.idle } };
      },
      counterfactual(S) {
        return [
          { ...S, seed: (S.seed ^ 1) >>> 0 },
          { ...S, _rng: (S._rng ^ 1) >>> 0 },
          ...(S.period < S.periods ? [{ ...S, shocks: S.shocks.map((s, i) => i >= S.period ? { ...s, mix: round2(clamp(s.mix + 0.05, 0.05, 0.95)) } : s) }] : []),
        ];
      },
    },
  };
})();
