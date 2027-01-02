'use strict';
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const icon = name => `<svg aria-hidden="true"><use href="#${name}"/></svg>`;

function selectButton(buttons,chosen) {
  buttons.forEach(button=>{
    button.setAttribute('aria-pressed',String(button===chosen));
    button.tabIndex=button===chosen?0:-1;
  });
}
function choices(id, render) {
  const group = $('#'+id);
  const buttons = [...group.querySelectorAll('button')];
  selectButton(buttons,group.querySelector('[aria-pressed=true]'));
  group.addEventListener('keydown', event => {
    const i=buttons.indexOf(event.target);
    const next={ArrowRight:i+1,ArrowDown:i+1,ArrowLeft:i-1,ArrowUp:i-1,Home:0,End:buttons.length-1}[event.key];
    if(next===undefined)return;
    event.preventDefault();
    const button=buttons.at(next%buttons.length);
    button.focus();
    button.click();
  });
  group.addEventListener('click', event => {
    const chosen = event.target.closest('button');
    if (!chosen) return;
    selectButton(buttons,chosen);
    render(chosen.dataset.key);
  });
}

function openPanel(id) {
  const previous = $('dialog[open]');
  if(previous) previous.close();
  const panel = $('#'+id);
  panel.showModal();
  panel.scrollTop=0;
}
