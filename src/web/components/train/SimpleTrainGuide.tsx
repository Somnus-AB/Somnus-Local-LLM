import type { ReactNode } from 'react';
import { clsx } from 'clsx';
import type { TrainingEnvStatus } from '../../../shared/training';
import { useTraining, selectActiveJobCount } from '../../state/trainingStore';
import { EnvCard } from './OverviewTab';
import '../../styles/train-guide.css';

/**
 * Simple mode for Train: the five things every training run needs, in plain words, each with one button.
 * It only reads the same state as the advanced tabs and opens them; nothing here starts a job by itself.
 */

interface Step {
  title: string;
  body: string;
  done: boolean;
  /** One button that opens the tool for this step; absent when the step carries its own controls. */
  action?: { label: string; run: () => void };
  /** Controls shown under the text (step 3 shows the training setup card here). */
  extra?: ReactNode;
}

const GLOSSARY: { term: string; meaning: string }[] = [
  { term: 'Base model', meaning: 'The model you start from. Training adjusts it; it does not start from nothing.' },
  { term: 'Dataset', meaning: 'Examples of good answers: a question and the answer you want back.' },
  { term: 'LoRA', meaning: 'A small add-on trained on top of the base model. Quick, and the base model stays unchanged.' },
  { term: 'Epoch', meaning: 'One full pass through all your examples. More passes learn more, and can also memorise.' },
  { term: 'Loss', meaning: 'How wrong the model still is on the examples. It should fall over time; a flat line means it stopped learning.' },
  { term: 'Compare', meaning: 'Runs the base model and your trained model on the same questions, so you can see if it really improved.' },
];

/**
 * What size of base model this PC can train with LoRA. The graphics memory is known before the training environment
 * is set up (from the system GPU check); `device` is only known after, so a missing device does not mean "no GPU".
 * The numbers are rough guidance: long examples need much more memory than short ones.
 */
export function trainableSizeAdvice(env: Pick<TrainingEnvStatus, 'gpuMemoryGb' | 'device'> | null): string {
  if (!env) return 'Checking this PC…';
  const gb = env.gpuMemoryGb ? Math.round(env.gpuMemoryGb) : null;
  if (!gb || env.device === 'cpu') {
    return 'No usable graphics card was found. Training would run on the processor, which is very slow. Start with the smallest base model.';
  }
  if (gb >= 16) return `About ${gb} GB of graphics memory: base models up to 4B train well. Keep examples short (about 2,000 tokens); very long examples can run out of memory.`;
  if (gb >= 10) return `About ${gb} GB of graphics memory: pick a 1.5B base model, or 4B with short examples.`;
  return `About ${gb} GB of graphics memory: use the smallest base models (0.5B to 1.5B).`;
}

export default function SimpleTrainGuide() {
  const datasetCount = useTraining((s) => s.datasets.length);
  const jobs = useTraining((s) => s.jobs);
  const activeJobs = useTraining(selectActiveJobCount);
  const env = useTraining((s) => s.env);
  const store = useTraining.getState;
  const finished = jobs.filter((j) => j.status === 'completed').length;

  const steps: Step[] = [
    {
      title: '1. Choose a goal',
      body: 'Decide what the model should get better at, such as writing code in one language, answering questions about your files, or your writing style. The goal decides which examples you need.',
      done: datasetCount > 0,
      action: { label: 'Next: add examples', run: () => store().setTab('datasets') },
    },
    {
      title: '2. Add examples',
      body: 'Each example is a question and the answer you want. A few hundred good examples are a useful start; quality matters more than count.',
      done: datasetCount > 0,
      action: {
        label: datasetCount > 0 ? `You have ${datasetCount} dataset${datasetCount === 1 ? '' : 's'}. Manage them` : 'Open datasets',
        run: () => store().setTab('datasets'),
      },
    },
    {
      title: '3. Pick a size this PC can handle',
      body: `${trainableSizeAdvice(env)} Training needs a one-time setup of its tools, which downloads several GB.`,
      done: Boolean(env?.ready),
      extra: <EnvCard />,
    },
    {
      title: '4. Run training',
      body: 'Pick the dataset and base model in the wizard; it fills in safe defaults. A long run can take hours or days. Progress is saved every 50 steps, so if a fine-tune stops (you stop it, the app closes, or the GPU runs out of memory) open the job and press Resume to continue from the last save instead of starting over.',
      done: finished > 0,
      action: {
        label: activeJobs > 0 ? 'Show the running job' : 'Start a training run',
        run: () => {
          const s = store();
          const running = s.jobs.find((j) => j.status === 'running') ?? s.jobs.find((j) => j.status === 'queued');
          if (activeJobs > 0 && running) s.openJob(running.id);
          else s.openWizard();
        },
      },
    },
    {
      title: '5. Test before you trust it',
      body: 'Compare the base model and your trained model on the same questions. Keep the trained model only if it is clearly better.',
      done: false,
      action: { label: 'Open compare', run: () => store().setTab('compare') },
    },
  ];

  return (
    <div className="lc-tr-guide">
      <header className="lc-tr-guide-head">
        <h1 className="lc-tr-guide-title">Train your own model</h1>
        <p className="lc-tr-guide-lede">Five steps, in order. Each step opens the tool it needs; nothing starts on its own.</p>
      </header>

      <ol className="lc-tr-guide-steps">
        {steps.map((s) => (
          <li key={s.title} className={clsx('lc-tr-guide-step', s.done && 'is-done')}>
            <div className="lc-tr-guide-step-text">
              <h2 className="lc-tr-guide-step-title">{s.title}</h2>
              <p>{s.body}</p>
            </div>
            {s.action && (
              <button type="button" className="lc-btn lc-tr-guide-action" onClick={s.action.run}>
                {s.action.label}
              </button>
            )}
            {s.extra && <div className="lc-tr-guide-extra">{s.extra}</div>}
          </li>
        ))}
      </ol>

      <section className="lc-tr-guide-glossary" aria-labelledby="tr-glossary">
        <h2 id="tr-glossary" className="lc-tr-guide-step-title">
          Words you will see
        </h2>
        <dl>
          {GLOSSARY.map((g) => (
            <div key={g.term} className="lc-tr-guide-term">
              <dt>{g.term}</dt>
              <dd>{g.meaning}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  );
}
