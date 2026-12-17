import { renderPage } from './renderPage.jsx';
import Workspace from './Workspace.jsx';

if (new URLSearchParams(window.location.search).get('tab') === 'datasets') {
  window.location.replace('/#datasets');
} else {
  renderPage(Workspace);
}
