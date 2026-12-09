import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
// Somnus typefaces, bundled for offline use (SPEC-PHASE3.md §2).
import '@fontsource-variable/geist';
import '@fontsource-variable/geist-mono';
// Base styles first (tokens → shell → brand → conversation → panels), then the feature workspaces' styles.
import './styles/tokens.css';
import './styles/app.css';
import './styles/brand.css';
import './styles/messages.css';
import './styles/composer.css';
import './styles/panels.css';
import './styles/devtools.css';
import './styles/reinforce.css';
import './styles/reinforce-live.css';
import './styles/train.css';
import App from './App';

const container = document.getElementById('root');
if (!container) throw new Error('Somnus AI DevTool: #root element is missing from index.html');

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
