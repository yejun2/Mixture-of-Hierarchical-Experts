const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const sectionLinks = Array.from(document.querySelectorAll('.section-nav a'));
const sections = sectionLinks.map(link => document.getElementById(link.hash.slice(1)));

function updateSectionNavigation() {
  const readingLine = window.innerHeight * 0.4;
  const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
  const currentSection = atEnd ? sections.at(-1) : sections.findLast(section => section.getBoundingClientRect().top <= readingLine);

  for (const link of sectionLinks) {
    if (link.hash === `#${currentSection?.id}`) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}

window.addEventListener('scroll', updateSectionNavigation, { passive: true });
window.addEventListener('resize', updateSectionNavigation);
updateSectionNavigation();

function selectDataset(selectedTab) {
  for (const tab of tabs) {
    const isSelected = tab === selectedTab;
    tab.setAttribute('aria-selected', String(isSelected));
    tab.tabIndex = isSelected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !isSelected;
  }
}

for (const tab of tabs) {
  tab.addEventListener('click', () => selectDataset(tab));
  tab.addEventListener('keydown', (event) => {
    const index = tabs.indexOf(tab);
    const nextIndices = {
      ArrowLeft: (index - 1 + tabs.length) % tabs.length,
      ArrowRight: (index + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    };
    const next = tabs[nextIndices[event.key]];
    if (!next) return;
    event.preventDefault();
    selectDataset(next);
    next.focus();
  });
}

const citation = document.getElementById('citation');
const copyButton = document.getElementById('copy-citation');
const copyStatus = document.getElementById('copy-status');

copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copyButton.textContent = 'Copied';
    copyStatus.textContent = 'BibTeX copied to the clipboard.';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.textContent = 'BibTeX selected';
    copyStatus.textContent = 'BibTeX selected. Press your copy shortcut to copy it.';
  }
});
