const FAR_RIDGE =
  'M0,200 L0,122 C54,116 96,96 152,100 C214,104 250,78 312,72 C372,66 414,94 474,100 C534,106 580,86 642,90 ' +
  'C710,94 752,114 822,110 C892,106 934,82 1004,78 C1072,74 1116,96 1176,98 C1236,100 1284,72 1346,76 ' +
  'C1396,80 1420,90 1440,92 L1440,200 Z';

const NEAR_RIDGE =
  'M0,200 L0,158 C76,150 138,132 216,138 C296,144 356,160 436,156 C516,152 578,138 658,144 C738,150 800,168 ' +
  '880,164 C960,160 1022,142 1100,138 C1178,134 1240,150 1320,152 C1380,154 1418,146 1440,144 L1440,200 Z';

/** Faint mountain silhouette pinned to the bottom of its (position: relative) container. */
export function Horizon() {
  return (
    <svg className="lc-horizon" viewBox="0 0 1440 200" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <path className="lc-horizon-far" d={FAR_RIDGE} />
      <path className="lc-horizon-near" d={NEAR_RIDGE} />
    </svg>
  );
}
