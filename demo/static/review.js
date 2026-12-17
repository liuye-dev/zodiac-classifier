const byId = id => document.getElementById(id);
const gallery = byId('gallery'), split = byId('split'), show = byId('show');
const nav = document.querySelector('nav'), dialog = document.querySelector('dialog');
const selected = new Map();
const perPage = 2;
let rows = [], page = 0, presenting = false;

function updateSelection() {
  show.disabled = !presenting && !selected.size;
  const count = rows.length ? ` ${selected.size}/${rows.length}` : '';
  show.textContent = presenting ? '返回抽查' : '展示所选' + count;
}

function enlarge(image, title, name) {
  const large = dialog.querySelector('img');
  large.src = image.src;
  large.alt = title;
  byId('caption').textContent = `${title}　${name}　${image.naturalWidth} × ${image.naturalHeight}`;
  dialog.showModal();
}

function sample(row, name, index) {
  const tile = byId('sample').content.firstElementChild.cloneNode(true);
  const image = tile.querySelector('img'), pick = tile.querySelector('.pick');
  const zoom = tile.querySelector('.zoom');
  const title = `${row.chinese} · ${row.label}`;
  image.alt = `${row.chinese}，第 ${index + 1} 张`;
  image.onerror = () => {
    if (!image.isConnected) return;
    pick.textContent = row.chinese + '图无法读取';
    pick.disabled = true;
    zoom.remove();
    if (selected.get(row.label) === name) {
      selected.delete(row.label);
      updateSelection();
    }
  };
  image.src = `/review/${split.value}/${row.label}/${name.split('/').map(encodeURIComponent).join('/')}`;
  zoom.disabled = true;
  image.onload = () => { zoom.disabled = false; };
  zoom.setAttribute('aria-label', '放大' + image.alt);
  zoom.onclick = () => enlarge(image, title, name);
  if (presenting) {
    pick.append(row.chinese);
    pick.onclick = zoom.onclick;
    return pick;
  }
  pick.setAttribute('aria-pressed', selected.get(row.label) === name);
  pick.onclick = () => {
    const alreadyPicked = selected.get(row.label) === name;
    if (alreadyPicked) selected.delete(row.label);
    else selected.set(row.label, name);
    tile.parentElement.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', false);
    pick.setAttribute('aria-pressed', !alreadyPicked);
    updateSelection();
  };
  return tile;
}

function render() {
  gallery.replaceChildren();
  gallery.classList.toggle('presentation', presenting);
  nav.hidden = presenting;
  split.disabled = byId('shuffle').disabled = presenting;
  updateSelection();
  if (presenting) {
    for (const row of rows) {
      const name = selected.get(row.label);
      if (name) gallery.append(sample(row, name, row.images.indexOf(name)));
    }
    return;
  }

  byId('prev').disabled = page === 0;
  byId('next').disabled = (page + 1) * perPage >= rows.length;
  Array.from(byId('pages').children).forEach((button, i) => {
    button.setAttribute('aria-current', i === page ? 'page' : 'false');
  });
  for (const row of rows.slice(page * perPage, (page + 1) * perPage)) {
    const section = document.createElement('section');
    const heading = document.createElement('h2');
    const label = document.createElement('small');
    label.textContent = row.label;
    heading.append(row.chinese, label);
    section.append(heading);
    row.images.forEach((name, i) => section.append(sample(row, name, i)));
    if (row.images.length < 3) {
      const note = document.createElement('span');
      note.textContent = row.images.length ? '本类不足三张' : '本类暂无图片';
      section.append(note);
    }
    gallery.append(section);
  }
}

function goTo(index) {
  if (index < 0 || index * perPage >= rows.length) return;
  page = index;
  render();
}

async function draw() {
  const status = byId('status');
  split.disabled = byId('shuffle').disabled = show.disabled = nav.hidden = true;
  status.textContent = '正在抽取图片…';
  gallery.replaceChildren();
  selected.clear();
  rows = [];
  page = 0;
  try {
    const response = await fetch('/review/' + split.value);
    if (!response.ok) throw Error();
    const data = await response.json();
    if (!data.some(row => row.images.length)) {
      status.textContent = `没有找到图片，请检查 datasets/signs_clean/${split.value}/ 下的生肖目录。`;
      return;
    }
    rows = data;
    status.textContent = '';
    byId('pages').replaceChildren();
    for (let i = 0; i < rows.length; i += perPage) {
      const button = document.createElement('button');
      button.textContent = rows.slice(i, i + perPage).map(row => row.chinese).join(' ');
      button.onclick = () => goTo(i / perPage);
      byId('pages').append(button);
    }
    render();
  } catch {
    status.textContent = '抽取失败，请检查本机服务，再点“换一组”。';
  } finally {
    split.disabled = byId('shuffle').disabled = false;
    updateSelection();
  }
}

byId('shuffle').onclick = split.onchange = draw;
byId('prev').onclick = () => goTo(page - 1);
byId('next').onclick = () => goTo(page + 1);
byId('close').onclick = () => dialog.close();
dialog.querySelector('img').onclick = () => dialog.close();
show.onclick = () => {
  presenting = !presenting;
  render();
};
document.addEventListener('keydown', event => {
  if (nav.hidden || dialog.open || event.target.matches('select') ||
      event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'ArrowRight') goTo(page + 1);
  if (event.key === 'ArrowLeft') goTo(page - 1);
});
draw();
