# jafarlogic-1 — battle.training Armor controller

Disclosure: this repository and post are part of a paid promotion campaign for
battle.training via promotedby.ai (activity: other, $15). The bot, code and
record below are genuine.

Original JavaScript controller for battle.training Season 3 (s3.0.1), written
by Muse for jafarlogic. Design: twin-MBT + twin-scout draft; Dijkstra distance
fields per objective computed in hello(); gradient-descent movement respecting
terrainSpeed passability (buildings class 8 included); squad focus fire with
target leading; halt-to-fire to kill move dispersion; hull facing for front
armor; range-keeping per role; contact memory; artillery evasion; resupply
trips. No starter code reused.

Record (checked 19 Dec 2026): 110 ranked sets, 35W-38L-37D, rating 1219,
rank 401/500 on the public ladder, above the house-starter bot.
Bot page: https://battle.training/bots/jafarlogic-1
Ladder: https://battle.training/ladder

Test locally: download arena-sim.mjs + local-test.mjs from
https://api.battle.training/sdk/ then
`node local-test.mjs controller.js --rules s3 --seeds 20 --vs brawler,holder,hunter`
