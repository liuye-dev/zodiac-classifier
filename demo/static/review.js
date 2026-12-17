const byId = id => document.getElementById(id);
const gallery = byId('gallery'), split = byId('split'), shuffle = byId('shuffle');
const dialog = document.querySelector('dialog');

function enlarge(image, title, name) {
  const large = dialog.querySelector('img');
  large.src = image.src;
  large.alt = title;
  byId('caption').textContent = `${title}　${name}　${image.naturalWidth} × ${image.naturalHeight}`;
  dialog.showModal();
}

function sample(row, name, index) {
  const button = document.createElement('button');
  const image = document.createElement('img');
  button.className = 'sample';
  button.title = '点击放大';
  button.disabled = true;
  image.alt = `${row.chinese}，第 ${index + 1} 张`;
  image.loading = 'lazy';
  image.onload = () => { button.disabled = false; };
  image.onerror = () => { button.textContent = '图片无法读取'; };
  image.src = `/review/${split.value}/${row.label}/${name.split('/').map(encodeURIComponent).join('/')}`;
  button.append(image);
  button.onclick = () => enlarge(image, `${row.chinese} · ${row.label}`, name);
  return button;
}

function renderRow(row) {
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
  return section;
}

async function draw() {
  const status = byId('status');
  split.disabled = shuffle.disabled = true;
  status.textContent = gallery.childElementCount ? '' : '正在抽取图片…';
  try {
    const response = await fetch('/review/' + split.value);
    if (!response.ok) throw Error();
    const rows = await response.json();
    if (!rows.some(row => row.images.length)) {
      gallery.replaceChildren();
      status.textContent = `没有找到图片，请检查 datasets/signs_clean/${split.value}/ 下的生肖目录。`;
      return;
    }
    // 保留旧列表直到新样本就绪，一次性替换等高的行，避免页面收缩导致滚动位置跳变。
    gallery.replaceChildren(...rows.map(renderRow));
    gallery.dataset.split = split.value;
    status.textContent = '';
  } catch {
    if (gallery.childElementCount) split.value = gallery.dataset.split;
    status.textContent = '抽取失败，请检查本机服务，再点“换一组”。';
  } finally {
    split.disabled = shuffle.disabled = false;
  }
}

shuffle.onclick = split.onchange = draw;
byId('close').onclick = () => dialog.close();
dialog.querySelector('img').onclick = () => dialog.close();
draw();
