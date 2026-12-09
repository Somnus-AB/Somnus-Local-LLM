import { describeDetected, detectApps } from '../src/server/skills/detect';

/** Prints which creative/dev tools the skills can use on this machine (SPEC-PHASE3 §23.1). Run: npx tsx scripts/detect-apps.ts */
console.log(describeDetected(detectApps()).join('\n'));
