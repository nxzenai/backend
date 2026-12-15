(() => {
  const body = document.body;
  const toggle = document.querySelector('[data-nx-menu]');
  const overlay = document.querySelector('[data-nx-overlay]');
  const close = () => {
    body.classList.remove('nx-nav-open');
    toggle?.setAttribute('aria-expanded', 'false');
  };
  toggle?.addEventListener('click', () => {
    const open = body.classList.toggle('nx-nav-open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  overlay?.addEventListener('click', close);
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape') close();
  });
  document.querySelectorAll('.nx-shell-nav a').forEach(link => link.addEventListener('click', close));

  document.querySelectorAll('table').forEach(table => {
    if (!table.closest('.tablewrap,.scroll')) {
      const wrapper = document.createElement('div');
      wrapper.className = 'tablewrap';
      table.before(wrapper);
      wrapper.append(table);
    }
  });
  document.querySelectorAll('[role="status"], [role="alert"]').forEach(node => {
    if (!node.hasAttribute('aria-live')) node.setAttribute('aria-live', node.getAttribute('role') === 'alert' ? 'assertive' : 'polite');
  });
  document.querySelectorAll('input,select,textarea').forEach((control, index) => {
    if (!control.id) control.id = `nx-control-${index + 1}`;
    const label = control.closest('label');
    if (label && !label.htmlFor) label.htmlFor = control.id;
  });
})();
