// jafarlogic-1 — original Armor controller for battle.training Season 3 (s3).
// Design: combined-arms squad, Dijkstra distance fields per objective computed in
// hello(), gradient-descent movement that respects terrainSpeed passability
// (buildings class 8 included), squad focus fire with target leading, halt-to-fire
// to kill move dispersion, hull facing for front armor, range-keeping per role,
// contact memory, artillery evasion, resupply trips. No starter code reused.
"use strict";
const FP = 65536, FULL = 4096;
const DRAFT = ["mbt", "mbt", "scout", "scout"]; // twin-MBT focus fire + scout screen/capture (tested best of 5 drafts)

let R = null, MAP = null, SIDE = 0, W = 0, H = 0;
let pass = null;            // Uint8Array passability from rules.terrainSpeed
let tileCost = null;        // Float32Array traversal cost
let fields = [];            // distance field per objective
let spawnField = null, enemyField = null, centreField = null;
let objectives0 = [], spawnXY = [0, 0], enemySpawnXY = [0, 0];
let memory = new Map();     // enemy id -> {kind,x,y,vx,vy,tick,hpFrac}
let unitState = new Map();  // own id -> {blockedTicks, lastHp, hurtTick, smokeTick, mineTick, role}
let missileTargetId = 0;
let lastSay = -999;

const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const dist = (ax, ay, bx, by) => Math.hypot(bx - ax, by - ay);
const angTo = (ax, ay, bx, by) => Math.round(Math.atan2(by - ay, bx - ax) / (2 * Math.PI) * FULL) & (FULL - 1);
function angDiff(a, b) { let d = (b - a) & (FULL - 1); return d > FULL / 2 ? d - FULL : d; }
const tileOf = (x, y) => [clamp(Math.floor(x / FP), 0, W - 1), clamp(Math.floor(y / FP), 0, H - 1)];
const groundH = i => (MAP.ground ? MAP.ground[i] : MAP.heights[i]);

// ---------- map analysis (hello) ----------
function buildGrid() {
  W = MAP.width; H = MAP.height;
  pass = new Uint8Array(W * H); tileCost = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const sp = R.terrainSpeed[MAP.terrain[i]] ?? 0;
    pass[i] = sp > 0 ? 1 : 0;
    tileCost[i] = sp > 0 ? FP / sp : 1e9;
    if (MAP.terrain[i] === 1) tileCost[i] *= 1.15; // forest: slow + blind, slight extra aversion
  }
}
// Dijkstra from a tile; 4-connected (corner rule), cost = tileCost of entered tile.
function dijkstra(sx, sy) {
  const field = new Float32Array(W * H).fill(Infinity);
  // find nearest passable start (objective centre may sit on a monument/wreck)
  let start = -1;
  outer: for (let r = 0; r < 8; r++)
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const x = sx + dx, y = sy + dy;
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      if (pass[y * W + x]) { start = y * W + x; break outer; }
    }
  if (start < 0) return field;
  const heap = new Int32Array(W * H + 16); let hn = 0;
  field[start] = 0; heap[hn++] = start;
  const relax = (ni, cd) => {
    if (!pass[ni]) return;
    const nd = cd + tileCost[ni];
    if (nd < field[ni] - 0.01) { // epsilon > Float32 rounding, else re-push loop
      field[ni] = nd;
      let i = hn++; heap[i] = ni;
      while (i > 0) { const p = (i - 1) >> 1; if (field[heap[p]] <= field[heap[i]]) break; const t = heap[p]; heap[p] = heap[i]; heap[i] = t; i = p; }
    }
  };
  while (hn > 0) {
    const cur = heap[0]; heap[0] = heap[--hn];
    let i = 0;
    for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < hn && field[heap[l]] < field[heap[m]]) m = l; if (r < hn && field[heap[r]] < field[heap[m]]) m = r; if (m === i) break; const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m; }
    const cx = cur % W, cy = (cur / W) | 0, cd = field[cur];
    if (cx + 1 < W) relax(cur + 1, cd);
    if (cx > 0) relax(cur - 1, cd);
    if (cy + 1 < H) relax(cur + W, cd);
    if (cy > 0) relax(cur - W, cd);
  }
  return field;
}
function fieldAt(field, x, y) {
  const [tx, ty] = tileOf(x, y);
  let v = field[ty * W + tx];
  if (isFinite(v)) return v;
  // impassable tile (shouldn't happen): best neighbour
  let best = Infinity;
  for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
    const nx = tx + dx, ny = ty + dy;
    if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
    best = Math.min(best, field[ny * W + nx]);
  }
  return best;
}
// Smooth gradient direction (unit vector in tile space) descending the field.
function gradientDir(field, x, y) {
  const [tx, ty] = tileOf(x, y);
  const at = (dx, dy) => {
    const nx = clamp(tx + dx, 0, W - 1), ny = clamp(ty + dy, 0, H - 1);
    const v = field[ny * W + nx];
    return isFinite(v) ? v : fieldAt(field, x, y) + 4;
  };
  let gx = (at(-1, -1) + 2 * at(-1, 0) + at(-1, 1)) - (at(1, -1) + 2 * at(1, 0) + at(1, 1));
  let gy = (at(-1, -1) + 2 * at(0, -1) + at(1, -1)) - (at(-1, 1) + 2 * at(0, 1) + at(1, 1));
  const m = Math.hypot(gx, gy);
  if (m < 1e-6) return null;
  return [gx / m, gy / m];
}

// ---------- line of sight / ballistics estimate ----------
// True if a direct shell from (ax,ay) eye height eh to (bx,by) plausibly arrives.
function shellClear(ax, ay, bx, by, eyeH) {
  const d = dist(ax, ay, bx, by) / FP;
  if (d < 0.5) return true;
  const steps = Math.max(2, Math.ceil(d * 2));
  const [atx, aty] = tileOf(ax, ay), [btx, bty] = tileOf(bx, by);
  const h0 = groundH(aty * W + atx) + eyeH, h1 = groundH(bty * W + btx) + 3;
  let forest = 0, lastForestTile = -1;
  for (let s = 1; s < steps; s++) {
    const t = s / steps;
    const x = ax + (bx - ax) * t, y = ay + (by - ay) * t;
    const [tx, ty] = tileOf(x, y), i = ty * W + tx, cls = MAP.terrain[i];
    const lineH = h0 + (h1 - h0) * t;
    if (cls === 6 || cls === 8) { if (MAP.heights[i] > lineH - 2) return false; }
    else if (MAP.heights[i] > lineH + 1) return false;
    if (cls === 1 && i !== lastForestTile) { lastForestTile = i; if (++forest >= (R.forestStopsShellsAfter ?? 4)) return false; }
  }
  return true;
}
function friendlyInLane(u, tx, ty, own) {
  const dx = tx - u.x, dy = ty - u.y, len2 = dx * dx + dy * dy;
  if (len2 === 0) return false;
  for (const f of own) {
    if (!f.alive || f.id === u.id || f.kind === "drone") continue;
    const t = ((f.x - u.x) * dx + (f.y - u.y) * dy) / len2;
    if (t < 0.04 || t > 0.97) continue;
    const px = u.x + dx * t, py = u.y + dy * t;
    if (dist(f.x, f.y, px, py) < FP * 0.85) return true;
  }
  return false;
}

// ---------- controller ----------
globalThis.controller = {
  draft(h) {
    const d = h.draft; if (!d) return undefined;
    const cost = DRAFT.reduce((c, k) => c + (d.costs[k] ?? 99), 0);
    return cost <= d.budget && DRAFT.every(k => d.roster.includes(k)) ? DRAFT.slice() : undefined;
  },
  hello(h) {
    R = h.rules; MAP = h.map; SIDE = h.side;
    buildGrid();
    objectives0 = h.objectives || [];
    fields = objectives0.map(o => { const [tx, ty] = tileOf(o.x, o.y); return dijkstra(tx, ty); });
    const sp = MAP.spawns[SIDE], ep = MAP.spawns[1 - SIDE];
    spawnXY = [(sp[0] + 0.5) * FP, (sp[1] + 0.5) * FP];
    enemySpawnXY = [(ep[0] + 0.5) * FP, (ep[1] + 0.5) * FP];
    spawnField = dijkstra(sp[0], sp[1]);
    enemyField = dijkstra(ep[0], ep[1]);
    memory = new Map(); unitState = new Map(); missileTargetId = 0;
  },
  tick(o) {
    if (!o.canMove) return { units: [] }; // startup window: any order part is refused
    const own = o.units.filter(u => u.alive);
    const tick = o.tick;
    // --- contact memory + velocity tracking
    const seenNow = new Set();
    for (const c of o.contacts) {
      seenNow.add(c.id);
      const m = memory.get(c.id);
      let vx = 0, vy = 0;
      if (m && tick > m.tick && tick - m.tick <= 10) {
        const dt = tick - m.tick;
        vx = m.vx * 0.55 + ((c.x - m.x) / dt) * 0.45;
        vy = m.vy * 0.55 + ((c.y - m.y) / dt) * 0.45;
      } else {
        const rad = c.heading / FULL * 2 * Math.PI;
        vx = Math.cos(rad) * Math.abs(c.speed); vy = Math.sin(rad) * Math.abs(c.speed);
      }
      memory.set(c.id, { kind: c.kind, x: c.x, y: c.y, vx, vy, tick, hpFrac: c.hpFrac, heading: c.heading });
    }
    for (const [id, m] of memory) if (tick - m.tick > 1200) memory.delete(id);
    const contacts = o.contacts;
    const groundContacts = contacts.filter(c => c.kind !== "drone");
    const droneContacts = contacts.filter(c => c.kind === "drone");

    // --- squad centroid of ground force
    const groundOwn = own.filter(u => u.kind !== "drone");
    let cx = spawnXY[0], cy = spawnXY[1];
    if (groundOwn.length) { cx = 0; cy = 0; for (const u of groundOwn) { cx += u.x; cy += u.y; } cx /= groundOwn.length; cy /= groundOwn.length; }

    // --- focus target: threat + finishable + near
    const threat = { missile: 118, artillery: 102, mbt: 96, apc: 62, engineer: 52, scout: 46, drone: 30 };
    function targetScore(c) {
      const d = dist(cx, cy, c.x, c.y) / FP;
      let s = (threat[c.kind] ?? 40) + (1 - c.hpFrac / FP) * 70 - d * 1.1;
      if (c.kind === "drone") s -= 45;
      return s;
    }
    let primary = null, pScore = -1e9;
    for (const c of contacts) { const s = targetScore(c); if (s > pScore) { pScore = s; primary = c; } }
    const primaryGround = groundContacts.length ? groundContacts.reduce((a, b) => targetScore(b) > targetScore(a) ? b : a) : null;

    // --- objectives state
    const objs = o.objectives || objectives0;
    const centreIdx = objs.reduce((bi, ob, i) => ob.weight > (objs[bi]?.weight ?? -1) ? i : bi, 0);
    const scoreDiff = o.score[SIDE] - o.score[1 - SIDE];
    const late = tick > 3600;

    function st(u) {
      let s = unitState.get(u.id);
      if (!s) { s = { blocked: 0, lastHp: u.hp, hurtTick: -999, smokeTick: -999, mineTick: -999, unstickUntil: 0, unstickDir: 1 }; unitState.set(u.id, s); }
      if (u.hp < s.lastHp) s.hurtTick = tick;
      s.lastHp = u.hp;
      s.blocked = u.blocked ? s.blocked + 1 : 0;
      return s;
    }

    // Objective desirability for a unit at (x,y): weight, ownership, contest, distance via field.
    function objValue(i, u) {
      const ob = objs[i]; if (!ob) return -1e9;
      const isCentre = i === centreIdx && ob.weight >= 3;
      let w = ob.weight;
      if (isCentre && tick < (R.objectives?.centreOpensAt ?? 500)) w *= 0.85; // still pre-position
      let v = w * 26;
      if (ob.owner === SIDE && ob.state === "held") v -= 34;          // already ours: low need
      if (ob.owner === 1 - SIDE) v += 16;                              // deny enemy income
      if (ob.state === "contested") v += 12;
      const d = fieldAt(fields[i], u.x, u.y);
      v -= (isFinite(d) ? d : 200) * 0.55;
      return v;
    }

    const orders = [];
    for (const u of own) {
      const spec = R.units[u.kind], s = st(u), ord = { id: u.id };
      const hpFrac = u.hp / u.maxHp;
      const recentlyHurt = tick - s.hurtTick < 60;
      // nearest enemies
      let near = null, nearD = Infinity, nearGround = null, nearGroundD = Infinity;
      for (const c of contacts) {
        const d = dist(u.x, u.y, c.x, c.y);
        if (d < nearD) { nearD = d; near = c; }
        if (c.kind !== "drone" && d < nearGroundD) { nearGroundD = d; nearGround = c; }
      }

      // ---------- decide movement goal ----------
      // goal: {field} or {xy:[x,y]} or null (hold); face: angle to face hull; reverse: bool
      let goal = null, face = null, reverse = false, speedCap = 1;
      const inFight = primaryGround && dist(u.x, u.y, primaryGround.x, primaryGround.y) < FP * 34;

      // artillery evasion overrides almost everything
      let evade = null;
      for (const inc of o.incoming || []) {
        if (dist(u.x, u.y, inc.x, inc.y) < FP * 4.2) { evade = inc; break; }
      }

      if (u.kind === "drone") {
        // Spotter: hover ahead of the ground force toward primary/enemy, keep clear of AA.
        let ax, ay;
        if (primaryGround) { ax = primaryGround.x; ay = primaryGround.y; }
        else if (memory.size) { let m = null; for (const v of memory.values()) if (!m || v.tick > m.tick) m = v; ax = m.x; ay = m.y; }
        else { ax = enemySpawnXY[0]; ay = enemySpawnXY[1]; }
        // desired point: 13 tiles short of the anchor, offset to a flank, but not past centre early
        const d = dist(cx, cy, ax, ay) || 1;
        const ux = (ax - cx) / d, uy = (ay - cy) / d;
        let gx = ax - ux * FP * 16 - uy * FP * 5, gy = ay - uy * FP * 16 + ux * FP * 5;
        // flee AA: scout/apc/engineer/artillery within 17 tiles (sensor 36 still spots from there)
        for (const c of contacts) {
          if (c.kind === "mbt" || c.kind === "missile" || c.kind === "drone") continue;
          const cd = dist(u.x, u.y, c.x, c.y);
          if (cd < FP * 17) { gx = u.x + (u.x - c.x) * 1.6; gy = u.y + (u.y - c.y) * 1.6; speedCap = 1; }
        }
        if (hpFrac < 0.4) { gx = cx - ux * FP * 6; gy = cy - uy * FP * 6; }
        goal = { xy: [clamp(gx, FP * 2, (W - 2) * FP), clamp(gy, FP * 2, (H - 2) * FP)] };
        if (dist(u.x, u.y, goal.xy[0], goal.xy[1]) < FP * 2.5) goal = null;
      } else if (evade && u.kind !== "mbt") {
        const a = Math.atan2(u.y - evade.y, u.x - evade.x) + Math.PI / 2;
        goal = { xy: [u.x + Math.cos(a) * FP * 7, u.y + Math.sin(a) * FP * 7] };
      } else if (u.kind === "scout" || u.kind === "apc") {
        // Capturer / screen. APC prefers heaviest, scout prefers nearest flank.
        let bestI = -1, bestV = -1e9;
        for (let i = 0; i < objs.length; i++) {
          let v = objValue(i, u);
          if (u.kind === "scout" && i === centreIdx && objs.length > 1) v -= 18;
          if (u.kind === "apc" && i === centreIdx) v += 14;
          if (v > bestV) { bestV = v; bestI = i; }
        }
        const ob = objs[bestI];
        const danger = nearGround && (nearGround.kind === "mbt" || nearGround.kind === "missile") && nearGroundD < FP * 24;
        const contestPush = ob && ob.owner === 1 - SIDE && ob.weight >= 3 && hpFrac > 0.45;
        const enemyDrone = droneContacts[0];
        if (u.kind === "scout" && enemyDrone && dist(u.x, u.y, enemyDrone.x, enemyDrone.y) < FP * 27 &&
            !(nearGround && (nearGround.kind === "mbt" || nearGround.kind === "missile") && nearGroundD < FP * 17)) {
          // hunt the spotter: killing it blinds their missile/artillery
          goal = dist(u.x, u.y, enemyDrone.x, enemyDrone.y) > FP * 11 ? { xy: [enemyDrone.x, enemyDrone.y] } : null;
          face = angTo(u.x, u.y, enemyDrone.x, enemyDrone.y);
        } else if (danger && !contestPush && (hpFrac < 0.75 || nearGroundD < FP * 15) && !(ob && dist(u.x, u.y, ob.x, ob.y) < ob.radius && ob.owner !== 1 - SIDE && hpFrac > 0.55)) {
          // kite back toward our MBTs / spawn
          goal = { xy: [cx, cy] }; face = angTo(u.x, u.y, nearGround.x, nearGround.y);
          if (dist(u.x, u.y, cx, cy) < FP * 5) goal = { field: spawnField };
        } else if (ob && dist(u.x, u.y, ob.x, ob.y) < ob.radius * 0.72 && ob.state !== "contested") {
          goal = null; // sit and score
          if (nearGround) face = angTo(u.x, u.y, nearGround.x, nearGround.y);
        } else if (bestI >= 0) goal = { field: fields[bestI], xy: [ob.x, ob.y] };
        if (evade) { const a = Math.atan2(u.y - evade.y, u.x - evade.x) + Math.PI / 2; goal = { xy: [u.x + Math.cos(a) * FP * 7, u.y + Math.sin(a) * FP * 7] }; }
      } else if (u.kind === "missile") {
        const ammoOut = u.ammo === 0;
        if (ammoOut) goal = { field: spawnField, xy: spawnXY };
        else if (primaryGround) {
          const d = dist(u.x, u.y, primaryGround.x, primaryGround.y) / FP;
          face = angTo(u.x, u.y, primaryGround.x, primaryGround.y);
          if (d < 20) { goal = { xy: [u.x + (u.x - primaryGround.x), u.y + (u.y - primaryGround.y)] }; }
          else if (d > 37) goal = { xy: [primaryGround.x, primaryGround.y] };
          else goal = null; // in the pocket: hold and lock
        } else {
          // trail the MBT line, offset toward spawn
          const mbt = groundOwn.find(v => v.kind === "mbt");
          if (mbt) {
            const d = dist(spawnXY[0], spawnXY[1], mbt.x, mbt.y) || 1;
            const gx = mbt.x + (spawnXY[0] - mbt.x) / d * FP * 11, gy = mbt.y + (spawnXY[1] - mbt.y) / d * FP * 11;
            goal = dist(u.x, u.y, gx, gy) > FP * 3 ? { xy: [gx, gy] } : null;
          } else goal = { field: fields[centreIdx], xy: [objs[centreIdx].x, objs[centreIdx].y] };
        }
        if (nearGround && nearGroundD < FP * 13) { goal = { xy: [u.x + (u.x - nearGround.x) * 1.5, u.y + (u.y - nearGround.y) * 1.5] }; }
      } else if (u.kind === "artillery") {
        if (u.ammo === 0) goal = { field: spawnField, xy: spawnXY };
        else if (nearGround && nearGroundD < FP * 19) goal = { xy: [u.x + (u.x - nearGround.x) * 1.5, u.y + (u.y - nearGround.y) * 1.5] };
        else {
          const anchor = primaryGround || null;
          const dSpawn = dist(u.x, u.y, spawnXY[0], spawnXY[1]) / FP;
          if (anchor && dist(u.x, u.y, anchor.x, anchor.y) / FP > 48) goal = { xy: [anchor.x, anchor.y] };
          else if (!anchor && dSpawn < 16) goal = { field: fields[centreIdx], xy: [objs[centreIdx].x, objs[centreIdx].y] };
          else goal = null;
        }
      } else if (u.kind === "engineer") {
        const mbt = groundOwn.find(v => v.kind === "mbt");
        if (recentlyHurt && u.charges && u.charges.smoke > 0 && tick - s.smokeTick > 200) { ord.ability = "smoke"; s.smokeTick = tick; }
        if (mbt && dist(u.x, u.y, mbt.x, mbt.y) > FP * 6) goal = { xy: [mbt.x, mbt.y] };
        else if (objs[centreIdx] && dist(u.x, u.y, objs[centreIdx].x, objs[centreIdx].y) < objs[centreIdx].radius && u.charges && u.charges.mine > 0 && tick - s.mineTick > 300 && !primaryGround) { ord.ability = "mine"; s.mineTick = tick; goal = null; }
        else goal = null;
        if (nearGround) face = angTo(u.x, u.y, nearGround.x, nearGround.y);
      } else { // mbt and any other direct-fire hull
        const ammoOut = u.ammo === 0;
        const ammoLow = u.ammo > 0 && u.ammo <= 3 && !inFight;
        if (ammoOut || ammoLow) goal = { field: spawnField, xy: spawnXY };
        else if (primaryGround) {
          const d = dist(u.x, u.y, primaryGround.x, primaryGround.y) / FP;
          face = angTo(u.x, u.y, primaryGround.x, primaryGround.y);
          const los = shellClear(u.x, u.y, primaryGround.x, primaryGround.y, spec.eyeHeight);
          const wantRange = primaryGround.kind === "mbt" ? 21 : primaryGround.kind === "missile" || primaryGround.kind === "artillery" ? 13 : 19;
          // if the enemy is scoring on a heavy objective, get inside its radius to contest:
          // duelling from 21 tiles while they bank 4-8 pts/tick loses the game on points
          let contestOb = null;
          for (let i = 0; i < objs.length; i++) {
            const ob = objs[i];
            if (ob.weight >= 3 && ob.owner === 1 - SIDE && dist(u.x, u.y, ob.x, ob.y) > ob.radius * 0.8) contestOb = { ob, i };
          }
          if (hpFrac < 0.32 && recentlyHurt && d < 26) {
            // reverse out, front armor to the threat
            reverse = true; goal = { xy: [u.x - (primaryGround.x - u.x), u.y - (primaryGround.y - u.y)] };
          } else if (contestOb && hpFrac > 0.4) goal = { field: fields[contestOb.i], xy: [contestOb.ob.x, contestOb.ob.y] };
          else if (!los) goal = { xy: [primaryGround.x, primaryGround.y] };       // close until we can see/shoot
          else if (d > wantRange + 4) goal = { xy: [primaryGround.x, primaryGround.y] };
          else if (d < 11 && primaryGround.kind === "mbt") { reverse = true; goal = { xy: [u.x - (primaryGround.x - u.x), u.y - (primaryGround.y - u.y)] }; }
          else goal = null; // firing pocket
          // halt-to-fire: if gun nearly ready and we have a shot, stop rolling
          if (goal && los && d <= spec.gun.maxRange / FP && u.reload <= 14) goal = null;
        } else {
          // no ground contact: take/contest the best objective; if all held, hunt memory/enemy spawn
          let bestI = -1, bestV = -1e9;
          for (let i = 0; i < objs.length; i++) { const v = objValue(i, u) + (i === centreIdx ? 10 : 0); if (v > bestV) { bestV = v; bestI = i; } }
          const ob = objs[bestI];
          const allHeld = objs.every(ob2 => ob2.owner === SIDE && ob2.state === "held");
          if (allHeld && !late) {
            let m = null; for (const v of memory.values()) if (v.kind !== "drone" && (!m || v.tick > m.tick)) m = v;
            goal = m && tick - m.tick < 900 ? { xy: [m.x, m.y] } : { field: enemyField, xy: enemySpawnXY };
          } else if (ob && dist(u.x, u.y, ob.x, ob.y) < ob.radius * 0.7 && ob.state !== "contested" && ob.owner === SIDE) {
            goal = null;
            // face the likely approach (enemy spawn)
            face = angTo(u.x, u.y, enemySpawnXY[0], enemySpawnXY[1]);
          } else if (bestI >= 0) goal = { field: fields[bestI], xy: [ob.x, ob.y] };
        }
        if (evade && hpFrac < 0.6) { const a = Math.atan2(u.y - evade.y, u.x - evade.x) + Math.PI / 2; goal = { xy: [u.x + Math.cos(a) * FP * 6, u.y + Math.sin(a) * FP * 6] }; reverse = false; }
      }

      // ---------- translate goal to steer/throttle ----------
      if (goal && o.canMove) {
        let dir = null;
        if (goal.field) dir = gradientDir(goal.field, u.x, u.y);
        if (!dir && goal.xy) {
          const d = dist(u.x, u.y, goal.xy[0], goal.xy[1]);
          if (d > FP * 0.6) dir = [(goal.xy[0] - u.x) / d, (goal.xy[1] - u.y) / d];
        }
        if (dir && u.kind !== "drone") {
          // separation from friendly ground hulls + wall repulsion
          let sx = 0, sy = 0;
          for (const f of groundOwn) {
            if (f.id === u.id) continue;
            const d = dist(u.x, u.y, f.x, f.y);
            if (d > 0 && d < FP * 2.6) { sx += (u.x - f.x) / d * (2.6 - d / FP); sy += (u.y - f.y) / d * (2.6 - d / FP); }
          }
          for (let k = 0; k < 8; k++) {
            const a = k * Math.PI / 4, px = u.x + Math.cos(a) * FP * 1.35, py = u.y + Math.sin(a) * FP * 1.35;
            const [tx, ty] = tileOf(px, py);
            if (!pass[ty * W + tx]) { sx -= Math.cos(a) * 0.55; sy -= Math.sin(a) * 0.55; }
          }
          dir = [dir[0] + sx * 0.45, dir[1] + sy * 0.45];
          const m = Math.hypot(dir[0], dir[1]) || 1; dir = [dir[0] / m, dir[1] / m];
        }
        if (dir) {
          const want = Math.round(Math.atan2(dir[1], dir[0]) / (2 * Math.PI) * FULL) & (FULL - 1);
          if (reverse && face !== null) {
            // keep front to threat, back away
            const d = angDiff(u.heading, face);
            ord.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
            ord.throttle = Math.abs(d) < 700 ? -Math.round(FP * 0.95) : -Math.round(FP * 0.3);
          } else {
            const d = angDiff(u.heading, want);
            ord.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
            const align = Math.cos(d / FULL * 2 * Math.PI);
            ord.throttle = Math.round(FP * speedCap * clamp(align, -0.25, 1));
            if (Math.abs(d) > 900) ord.throttle = Math.round(FP * 0.12); // turn mostly in place
          }
        }
        // unstick
        if (s.blocked >= 12) { s.unstickUntil = tick + 16; s.unstickDir = -s.unstickDir; s.blocked = 0; }
        if (tick < s.unstickUntil) { ord.throttle = -FP; ord.steer = FP * s.unstickDir; }
      } else {
        ord.throttle = 0;
        if (face !== null && o.canMove) {
          const d = angDiff(u.heading, face);
          if (Math.abs(d) > 60) ord.steer = clamp(Math.round(d / spec.turnRate * FP), -FP, FP);
        }
      }

      // ---------- weapons ----------
      const gun = spec.gun;
      function leadPoint(c, shellSpeed) {
        const m = memory.get(c.id);
        const d = dist(u.x, u.y, c.x, c.y);
        const t = shellSpeed > 0 ? d / shellSpeed : 0;
        const vx = m ? m.vx : 0, vy = m ? m.vy : 0;
        return [Math.round(c.x + vx * t), Math.round(c.y + vy * t)];
      }
      function bestOwnTarget(filter) {
        let bt = null, bs = -1e9;
        for (const c of contacts) {
          if (filter && !filter(c)) continue;
          const sc = targetScore(c) - dist(u.x, u.y, c.x, c.y) / FP * 0.8;
          if (sc > bs) { bs = sc; bt = c; }
        }
        return bt;
      }

      if (u.kind === "drone") {
        // no weapon
      } else if (gun.mode === "direct" && u.kind === "missile") {
        // lock management: keep one target until dead/gone
        let tgt = contacts.find(c => c.id === missileTargetId && c.kind !== "drone") || null;
        if (!tgt) { tgt = bestOwnTarget(c => c.kind !== "drone"); missileTargetId = tgt ? tgt.id : 0; }
        if (tgt) {
          ord.target = tgt.id;
          ord.aimAt = [tgt.x, tgt.y];
          const d = dist(u.x, u.y, tgt.x, tgt.y);
          const locked = (u.lockTicks ?? 0) >= (gun.lockTicks ?? 50) && u.lockTarget === tgt.id;
          if (u.reload === 0 && u.ammo !== 0 && locked && d >= gun.minRange && d <= gun.maxRange) ord.fire = true;
        }
      } else if (gun.mode === "indirect") {
        // artillery: shoot clustered / slow / objective targets, lead for flight time
        let bt = null, bs = -1e9;
        for (const c of groundContacts) {
          const d = dist(u.x, u.y, c.x, c.y);
          if (d < gun.minRange || d > gun.maxRange) continue;
          const m = memory.get(c.id), spd = m ? Math.hypot(m.vx, m.vy) : 0;
          let sc = targetScore(c) - spd / FP * 2600;
          for (const c2 of groundContacts) if (c2.id !== c.id && dist(c.x, c.y, c2.x, c2.y) < FP * 3) sc += 26;
          if (sc > bs) { bs = sc; bt = c; }
        }
        if (bt && u.reload === 0 && u.ammo !== 0) {
          const dTiles = dist(u.x, u.y, bt.x, bt.y) / FP;
          const flightTicks = (2 + 0.05 * dTiles) * 20;
          const m = memory.get(bt.id);
          const px = Math.round(bt.x + (m ? m.vx : 0) * flightTicks), py = Math.round(bt.y + (m ? m.vy : 0) * flightTicks);
          let friendNear = false;
          for (const f of groundOwn) if (dist(f.x, f.y, px, py) < FP * 4.6) friendNear = true;
          if (!friendNear) ord.fire = [px, py];
        } else if (bt) ord.aimAt = [bt.x, bt.y];
        // secondary MG vs close drone/soft
        if (!ord.fire && spec.secondary && u.reload2 === 0) {
          const t2 = bestOwnTarget(c => dist(u.x, u.y, c.x, c.y) <= spec.secondary.maxRange);
          if (t2) { ord.aimAt = [t2.x, t2.y]; if (Math.abs(angDiff(u.turret, angTo(u.x, u.y, t2.x, t2.y))) <= spec.secondary.aimTolerance) ord.fire = true; }
        }
      } else if (gun.mode === "direct") {
        // mbt / scout / apc
        const canHitAir = gun.antiAir !== false;
        let tgt = null;
        if (primary && (primary.kind !== "drone" || canHitAir)) tgt = primary;
        if (!tgt || dist(u.x, u.y, tgt.x, tgt.y) > gun.maxRange * 1.15) {
          const alt = bestOwnTarget(c => c.kind !== "drone" || canHitAir);
          if (alt) tgt = alt;
        }
        // AA units prefer a close drone over a distant hull
        if (canHitAir && droneContacts.length) {
          const dc = droneContacts[0];
          if (dist(u.x, u.y, dc.x, dc.y) <= gun.maxRange && (!tgt || tgt.kind === "mbt")) tgt = dc;
        }
        if (tgt) {
          const lp = leadPoint(tgt, gun.shellSpeed);
          ord.aimAt = lp;
          const d = dist(u.x, u.y, tgt.x, tgt.y);
          const speedFrac = spec.maxSpeed ? Math.abs(u.speed) / spec.maxSpeed : 0;
          const dispersion = (gun.moveDispersion ?? 0) * speedFrac;
          const tgtRadius = (R.units[tgt.kind]?.radius ?? FP * 0.5);
          const angRadius = Math.atan2(tgtRadius, Math.max(d, 1)) / (2 * Math.PI) * FULL;
          const expected = Math.max(1, gun.damage - (R.units[tgt.kind]?.armor?.[0] ?? 0));
          const worthIt = u.kind === "mbt" || expected >= 3 || tgt.kind === "drone" || tgt.hpFrac < FP * 0.22;
          const aligned = Math.abs(angDiff(u.turret, angTo(u.x, u.y, lp[0], lp[1]))) <= Math.max(7, gun.aimTolerance * 0.85);
          if (u.reload === 0 && u.ammo !== 0 && d <= gun.maxRange * 0.995 && aligned && worthIt &&
              (dispersion <= angRadius * 1.35 || d < FP * 9) &&
              shellClear(u.x, u.y, lp[0], lp[1], spec.eyeHeight) &&
              !friendlyInLane(u, lp[0], lp[1], own)) {
            ord.fire = true;
          }
        }
      } else if (spec.secondary) {
        // engineer MG fires along hull
        const t2 = bestOwnTarget(c => dist(u.x, u.y, c.x, c.y) <= spec.secondary.maxRange);
        if (t2 && u.reload2 === 0) {
          const lp = leadPoint(t2, spec.secondary.shellSpeed);
          if (Math.abs(angDiff(u.heading, angTo(u.x, u.y, lp[0], lp[1]))) <= 46 && shellClear(u.x, u.y, lp[0], lp[1], spec.eyeHeight)) ord.fire = true;
          else if (o.canMove && !goal) ord.steer = clamp(Math.round(angDiff(u.heading, angTo(u.x, u.y, lp[0], lp[1])) / spec.turnRate * FP), -FP, FP);
        }
      }
      orders.push(ord);
    }
    const out = { units: orders };
    if (tick - lastSay >= 400) { lastSay = tick; out.say = primaryGround ? "focus " + primaryGround.kind : "taking objectives"; }
    return out;
  },
};
