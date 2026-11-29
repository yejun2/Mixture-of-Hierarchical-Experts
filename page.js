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

function selectTab(tabs, selectedTab) {
  for (const tab of tabs) {
    const isSelected = tab === selectedTab;
    tab.setAttribute('aria-selected', String(isSelected));
    tab.tabIndex = isSelected ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !isSelected;
  }
}

for (const tabList of document.querySelectorAll('[role="tablist"]')) {
  const tabs = Array.from(tabList.querySelectorAll('[role="tab"]'));
  for (const tab of tabs) {
    tab.addEventListener('click', () => selectTab(tabs, tab));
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
      selectTab(tabs, next);
      next.focus();
    });
  }
}

const methodTabList = document.querySelector('.method-tabs');
const methodTabs = Array.from(methodTabList.querySelectorAll('[role="tab"]'));

function showLinkedMethodFigure() {
  const panelId = window.location.hash.slice(1);
  const linkedTab = methodTabs.find(tab => tab.getAttribute('aria-controls') === panelId);
  if (!linkedTab) return;
  selectTab(methodTabs, linkedTab);
  methodTabList.scrollIntoView({ block: 'start' });
}

window.addEventListener('hashchange', showLinkedMethodFigure);
showLinkedMethodFigure();
