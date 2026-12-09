import type { DataCollector } from '../../../../shared/collector';
import { StatusChip } from '../TrainUi';
import { collectorChipText, collectorTone } from './collectorLogic';

/** Datasets list chip, e.g. "COLLECTING · 1,240 EXAMPLES · NEXT IN 4H". */
export function CollectorStatusChip({ collector, now }: { collector: DataCollector; now: number }) {
  return (
    <StatusChip tone={collectorTone(collector)} title={`Data collector: ${collector.description}`}>
      {collectorChipText(collector, now)}
    </StatusChip>
  );
}
