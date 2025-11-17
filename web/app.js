const products = [
  {
    id: 'hk-lipstick',
    name: '轻盈雾面唇釉',
    price: 19.9,
    currency: 'USD',
    rating: 4.7,
    tag: '美妆 · HK仓',
    description: '轻盈显色，适合亚洲肤色，支持跨境小包直邮。',
    image: 'https://images.unsplash.com/photo-1612810432633-96f64dc8ccb6?auto=format&fit=crop&w=500&q=60'
  },
  {
    id: 'jp-headphone',
    name: '日系降噪耳机',
    price: 129,
    currency: 'USD',
    rating: 4.9,
    tag: '数码 · JP仓',
    description: '长续航、双设备切换，支持快速清关。',
    image: 'https://images.unsplash.com/photo-1518444028785-8c7690e68f6c?auto=format&fit=crop&w=500&q=60'
  },
  {
    id: 'eu-coffee',
    name: '精品手冲咖啡豆',
    price: 24,
    currency: 'USD',
    rating: 4.6,
    tag: '食品 · EU仓',
    description: '浅烘果酸风味，每日新鲜烘焙装袋，含关税预估。',
    image: 'https://images.unsplash.com/photo-1461023058943-07fcbe16d735?auto=format&fit=crop&w=500&q=60'
  },
  {
    id: 'us-sneaker',
    name: '户外复古运动鞋',
    price: 89,
    currency: 'USD',
    rating: 4.5,
    tag: '鞋服 · US仓',
    description: '复古跑鞋款，支持多尺码、可走美国仓头程。',
    image: 'https://images.unsplash.com/photo-1549298916-b41d501d3772?auto=format&fit=crop&w=500&q=60'
  },
  {
    id: 'sea-skin',
    name: '清透防晒乳',
    price: 16,
    currency: 'USD',
    rating: 4.4,
    tag: '美妆 · SEA仓',
    description: 'PA++++ 高倍防晒，质地水润不搓泥，含海外批次追踪。',
    image: 'https://images.unsplash.com/photo-1506617420156-8e4536971650?auto=format&fit=crop&w=500&q=60'
  }
];

const avatarPool = [
  'https://images.unsplash.com/photo-1527980965255-d3b416303d12?auto=format&fit=crop&w=200&q=60',
  'https://images.unsplash.com/photo-1524504388940-b1c1722653e1?auto=format&fit=crop&w=200&q=60',
  'https://images.unsplash.com/photo-1521572267360-ee0c2909d518?auto=format&fit=crop&w=200&q=60',
  'https://images.unsplash.com/photo-1502685104226-ee32379fefbe?auto=format&fit=crop&w=200&q=60',
  'https://images.unsplash.com/photo-1524504388940-b1c1722653e1?auto=format&fit=crop&w=200&q=60'
];

const randomAvatar = () => avatarPool[Math.floor(Math.random() * avatarPool.length)];

const state = {
  cart: new Map(),
  favorites: new Set(),
  accounts: [],
  orders: [
    { id: 'PO-2101', items: 2, total: 158.9, status: '已支付', channel: '跨境直邮', type: 'purchase' },
    { id: 'SO-3150', items: 1, total: 89, status: '待发货', channel: '美西仓', type: 'fulfill' },
  ],
  userProfile: {
    registered: false,
    name: '访客',
    email: '',
    phone: '',
    role: 'user',
    address: '',
    avatar: randomAvatar(),
  },
};

const views = {
  home: document.querySelector('#home-view'),
  auth: document.querySelector('#auth-panel'),
  profile: document.querySelector('#profile-view'),
};

const productListEl = document.querySelector('#product-list');
const cartEl = document.querySelector('#cart');
const favoritesEl = document.querySelector('#favorites');
const adminProductListEl = document.querySelector('#admin-product-list');
const productCountBadgeEl = document.querySelector('#product-count-badge');
const statusGridEl = document.querySelector('#status-grid');
const accountListEl = document.querySelector('#account-list');
const profileStatsEl = document.querySelector('#profile-stats');
const orderListEl = document.querySelector('#order-list');
const userOrdersEl = document.querySelector('#user-orders');
const adminPanel = document.querySelector('#admin-panel');
const userPanel = document.querySelector('#user-panel');

const metricStockEl = document.querySelector('#metric-stock');
const metricCartEl = document.querySelector('#metric-cart');
const metricFavEl = document.querySelector('#metric-fav');
const summaryCountEl = document.querySelector('#summary-count');
const summaryTotalEl = document.querySelector('#summary-total');

const avatarImgEl = document.querySelector('#avatar-img');
const avatarNameEl = document.querySelector('#avatar-name');
const avatarRoleEl = document.querySelector('#avatar-role');
const profileAvatarEl = document.querySelector('#profile-avatar');
const profileTitleEl = document.querySelector('#profile-title');
const profileRoleBadgeEl = document.querySelector('#profile-role-badge');
const profileStatusEl = document.querySelector('#profile-status');
const adminHintEl = document.querySelector('#admin-hint');
const authStatusEl = document.querySelector('#auth-status');

function setView(name) {
  Object.entries(views).forEach(([key, el]) => {
    const isActive = key === name;
    el.classList.toggle('view--active', isActive);
    el.hidden = !isActive;
  });
}

function renderAvatar() {
  const { avatar, name, role, registered } = state.userProfile;
  avatarImgEl.src = avatar;
  avatarImgEl.alt = name;
  avatarNameEl.textContent = name || '访客';
  avatarRoleEl.textContent = registered ? (role === 'admin' ? '管理员' : '用户') : '未注册';
  profileAvatarEl.src = avatar;
  profileRoleBadgeEl.textContent = role === 'admin' ? '管理员' : '用户';
  profileTitleEl.textContent = `欢迎，${name || '访客'}`;
}

function renderProducts(items) {
  productListEl.innerHTML = '';
  const template = document.querySelector('#product-card');

  items.forEach((item) => {
    const node = template.content.cloneNode(true);
    const card = node.querySelector('.card');
    card.dataset.id = item.id;
    node.querySelector('img').src = item.image;
    node.querySelector('img').alt = item.name;
    node.querySelector('h3').textContent = item.name;
    node.querySelector('.price').textContent = `${item.currency} $${item.price}`;
    node.querySelector('.description').textContent = item.description;
    node.querySelector('.tag').textContent = item.tag;
    node.querySelector('.rating').textContent = `⭐️ ${item.rating}`;

    const favButton = node.querySelector('.toggle-fav');
    favButton.textContent = state.favorites.has(item.id) ? '已收藏' : '收藏';
    favButton.dataset.id = item.id;

    const addButton = node.querySelector('.add-cart');
    addButton.dataset.id = item.id;

    productListEl.appendChild(node);
  });

  metricStockEl.textContent = items.length;
}

function slugify(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/(^-|-$)/g, '')
    .slice(0, 24);
}

function renderAdminProducts() {
  adminProductListEl.innerHTML = '';

  if (!products.length) {
    const empty = document.querySelector('#table-empty').content.cloneNode(true);
    adminProductListEl.appendChild(empty);
    productCountBadgeEl.textContent = '0 件';
    return;
  }

  products.forEach((product) => {
    const row = document.createElement('div');
    row.className = 'table__row';
    row.innerHTML = `
      <div>
        <strong>${product.name}</strong>
        <div class="table__meta">${product.tag}</div>
      </div>
      <div>${product.currency} $${product.price}</div>
      <div>⭐️ ${product.rating}</div>
      <div>${product.id}</div>
      <div class="table__actions">
        <button class="btn" data-action="remove-product" data-id="${product.id}">下架</button>
      </div>
    `;
    adminProductListEl.appendChild(row);
  });

  productCountBadgeEl.textContent = `${products.length} 件`;
}

function renderStatusCards() {
  const summary = {
    products: products.length,
    cartItems: Array.from(state.cart.values()).reduce((a, b) => a + b, 0),
    favorites: state.favorites.size,
    accounts: state.accounts.length,
    orders: state.orders.length,
  };

  const cards = [
    { title: '商品总数', value: summary.products, note: '可随时新增/下架' },
    { title: '购物车数量', value: summary.cartItems, note: '实时同步前台' },
    { title: '收藏夹', value: summary.favorites, note: '用户关注度' },
    { title: '账号数', value: summary.accounts, note: '运营/客服等角色' },
    { title: '订单总览', value: summary.orders, note: '含用户与履约' },
  ];

  statusGridEl.innerHTML = '';
  cards.forEach((card) => {
    const el = document.createElement('div');
    el.className = 'status-card';
    el.innerHTML = `
      <strong>${card.value}</strong>
      <div>${card.title}</div>
      <p class="muted">${card.note}</p>
    `;
    statusGridEl.appendChild(el);
  });
}

function renderCart() {
  cartEl.innerHTML = '';
  let total = 0;
  let count = 0;

  state.cart.forEach((quantity, id) => {
    const product = products.find((p) => p.id === id);
    if (!product) return;
    const row = document.createElement('div');
    row.className = 'cart-item';
    row.innerHTML = `
      <div>
        <strong>${product.name}</strong>
        <div class="cart-item__meta">${product.currency} $${product.price} · ${product.tag}</div>
      </div>
      <div class="cart-item__controls">
        <button class="btn" data-id="${id}" data-action="decrease">-</button>
        <span class="quantity">${quantity}</span>
        <button class="btn" data-id="${id}" data-action="increase">+</button>
      </div>
    `;
    cartEl.appendChild(row);
    total += product.price * quantity;
    count += quantity;
  });

  if (!state.cart.size) {
    const empty = document.querySelector('#table-empty').content.cloneNode(true);
    cartEl.appendChild(empty);
  }

  summaryCountEl.textContent = count;
  summaryTotalEl.textContent = `$${total.toFixed(2)}`;
  metricCartEl.textContent = count;
  renderProfileStats();
}

function renderFavorites() {
  favoritesEl.innerHTML = '';
  if (!state.favorites.size) {
    const empty = document.querySelector('#table-empty').content.cloneNode(true);
    favoritesEl.appendChild(empty);
    metricFavEl.textContent = 0;
    return;
  }

  state.favorites.forEach((id) => {
    const product = products.find((p) => p.id === id);
    if (!product) return;
    const row = document.createElement('div');
    row.className = 'fav-item';
    row.innerHTML = `
      <div>
        <strong>${product.name}</strong>
        <div class="cart-item__meta">${product.tag}</div>
      </div>
      <button class="btn" data-id="${id}" data-action="remove-fav">移除</button>
    `;
    favoritesEl.appendChild(row);
  });

  metricFavEl.textContent = state.favorites.size;
  renderProfileStats();
}

function addToCart(id) {
  const current = state.cart.get(id) || 0;
  state.cart.set(id, current + 1);
  renderCart();
}

function toggleFavorite(id) {
  if (state.favorites.has(id)) {
    state.favorites.delete(id);
  } else {
    state.favorites.add(id);
  }
  renderProducts(filterAndSort());
  renderFavorites();
}

function filterAndSort() {
  const query = document.querySelector('#search').value.trim().toLowerCase();
  const sortBy = document.querySelector('#sort').value;

  let filtered = products.filter((item) =>
    item.name.toLowerCase().includes(query) || item.tag.toLowerCase().includes(query)
  );

  if (sortBy === 'price') {
    filtered = filtered.sort((a, b) => a.price - b.price);
  } else if (sortBy === 'rating') {
    filtered = filtered.sort((a, b) => b.rating - a.rating);
  }

  return filtered;
}

function handleProductClick(event) {
  const { target } = event;
  if (target.classList.contains('add-cart')) {
    addToCart(target.dataset.id);
  }
  if (target.classList.contains('toggle-fav')) {
    toggleFavorite(target.dataset.id);
  }
}

function ensureAdmin(event) {
  if (state.userProfile.role !== 'admin') {
    if (event) event.preventDefault();
    alert('仅管理员可操作，请在个人信息中切换为管理员身份。');
    return false;
  }
  return true;
}

function handleAdminProductList(event) {
  const { target } = event;
  if (target.dataset.action === 'remove-product') {
    if (!ensureAdmin(event)) return;
    const id = target.dataset.id;
    const index = products.findIndex((p) => p.id === id);
    if (index >= 0) {
      products.splice(index, 1);
      state.cart.delete(id);
      state.favorites.delete(id);
      renderProducts(filterAndSort());
      renderCart();
      renderFavorites();
      renderAdminProducts();
      renderStatusCards();
    }
  }
}

function handleProductForm(event) {
  event.preventDefault();
  if (!ensureAdmin(event)) return;
  const form = event.target;
  const name = form['name'].value.trim();
  const price = parseFloat(form['price'].value) || 0;
  const currency = form['currency'].value.trim() || 'USD';
  const rating = Math.min(5, Math.max(0, parseFloat(form['rating'].value) || 0));
  const tag = form['tag'].value.trim() || '未分组';
  const description = form['description'].value.trim() || '暂无描述';
  const image = form['image'].value.trim() || 'https://images.unsplash.com/photo-1523275335684-37898b6baf30?auto=format&fit=crop&w=500&q=60';

  if (!name || !price) return;

  const id = `${slugify(name)}-${Date.now().toString().slice(-4)}`;
  products.unshift({ id, name, price, currency, rating, tag, description, image });

  renderProducts(filterAndSort());
  renderCart();
  renderFavorites();
  renderAdminProducts();
  renderStatusCards();
  form.reset();
  form['currency'].value = currency;
}

function handleAccountForm(event) {
  event.preventDefault();
  if (!ensureAdmin(event)) return;
  const form = event.target;
  const account = {
    id: crypto.randomUUID ? crypto.randomUUID() : `acc-${Date.now()}`,
    name: form['name'].value.trim(),
    email: form['email'].value.trim(),
    role: form['role'].value,
    status: form['status'].value,
    notes: form['notes'].value.trim(),
  };

  state.accounts.unshift(account);
  renderAccounts();
  renderStatusCards();
  form.reset();
}

function renderAccounts() {
  accountListEl.innerHTML = '';

  if (!state.accounts.length) {
    const empty = document.querySelector('#table-empty').content.cloneNode(true);
    accountListEl.appendChild(empty);
    return;
  }

  state.accounts.forEach((user) => {
    const row = document.createElement('div');
    row.className = 'table__row';
    row.innerHTML = `
      <div>
        <strong>${user.name}</strong>
        <div class="table__meta">${user.email}</div>
      </div>
      <div>${user.role}</div>
      <div>${user.status}</div>
      <div>${user.notes || '—'}</div>
      <div class="table__actions">
        <button class="btn" data-action="remove-account" data-id="${user.id}">删除</button>
      </div>
    `;
    accountListEl.appendChild(row);
  });
}

function handleAccountList(event) {
  const { target } = event;
  if (target.dataset.action === 'remove-account') {
    if (!ensureAdmin(event)) return;
    const id = target.dataset.id;
    state.accounts = state.accounts.filter((acc) => acc.id !== id);
    renderAccounts();
    renderStatusCards();
  }
}

function handleCartClick(event) {
  const { target } = event;
  if (!target.dataset.action) return;
  const { id, action } = target.dataset;

  const quantity = state.cart.get(id) || 0;
  if (action === 'increase') {
    state.cart.set(id, quantity + 1);
  } else if (action === 'decrease') {
    if (quantity <= 1) {
      state.cart.delete(id);
    } else {
      state.cart.set(id, quantity - 1);
    }
  }
  renderCart();
}

function renderOrders(targetEl, list) {
  targetEl.innerHTML = '';
  if (!list.length) {
    const empty = document.querySelector('#table-empty').content.cloneNode(true);
    targetEl.appendChild(empty);
    return;
  }

  list.forEach((order) => {
    const row = document.createElement('div');
    row.className = 'table__row';
    row.innerHTML = `
      <div>
        <strong>${order.id}</strong>
        <div class="table__meta">${order.channel}</div>
      </div>
      <div>${order.items} 件</div>
      <div>$${order.total}</div>
      <div>${order.status}</div>
      <div class="table__actions"><span class="badge">${order.type === 'purchase' ? '购买' : '履约'}</span></div>
    `;
    targetEl.appendChild(row);
  });
}

function renderProfileStats() {
  const cartItems = Array.from(state.cart.values()).reduce((a, b) => a + b, 0);
  const cards = [
    { title: '购物车', value: cartItems, note: '待结算商品' },
    { title: '收藏夹', value: state.favorites.size, note: '关注清单' },
    { title: '历史订单', value: state.orders.length, note: '含售卖与履约' },
    { title: '身份', value: state.userProfile.role === 'admin' ? '管理员' : '用户', note: '可在资料中切换' },
  ];

  profileStatsEl.innerHTML = '';
  cards.forEach((card) => {
    const el = document.createElement('div');
    el.className = 'status-card';
    el.innerHTML = `
      <strong>${card.value}</strong>
      <div>${card.title}</div>
      <p class="muted">${card.note}</p>
    `;
    profileStatsEl.appendChild(el);
  });
}

function renderProfileForm() {
  const form = document.querySelector('#profile-form');
  form['name'].value = state.userProfile.name;
  form['email'].value = state.userProfile.email;
  form['phone'].value = state.userProfile.phone;
  form['role'].value = state.userProfile.role;
  form['address'].value = state.userProfile.address;
}

function renderProfileCenter() {
  renderAvatar();
  renderProfileForm();
  renderProfileStats();
  renderOrders(orderListEl, state.orders.slice(0, 3));
  renderOrders(userOrdersEl, state.orders);
  const isAdmin = state.userProfile.role === 'admin';
  adminPanel.hidden = !isAdmin;
  userPanel.hidden = false;
  adminHintEl.textContent = isAdmin ? '管理员权限已启用' : '需要管理员身份才能操作';
  profileStatusEl.textContent = isAdmin ? '管理员视图可用' : '用户视图可用';
}

function handleProfileForm(event) {
  event.preventDefault();
  const form = event.target;
  state.userProfile = {
    ...state.userProfile,
    name: form['name'].value.trim() || '访客',
    email: form['email'].value.trim(),
    phone: form['phone'].value.trim(),
    role: form['role'].value,
    address: form['address'].value.trim(),
    registered: true,
  };
  renderProfileCenter();
  renderStatusCards();
}

function handleRegister(event) {
  event.preventDefault();
  const form = event.target;
  state.userProfile = {
    registered: true,
    name: form['name'].value.trim() || '访客',
    email: form['email'].value.trim(),
    phone: form['phone'].value.trim(),
    role: form['role'].value,
    address: form['address'].value.trim(),
    avatar: state.userProfile.avatar || randomAvatar(),
  };
  renderProfileCenter();
  renderStatusCards();
  setView('profile');
}

function handleCheckout() {
  if (!state.cart.size) {
    alert('购物车为空，请先添加商品。');
    return;
  }
  const destination = document.querySelector('#region').value;
  const notes = document.querySelector('#notes').value;
  const cartEntries = Array.from(state.cart.entries());
  const total = cartEntries.reduce((sum, [id, qty]) => {
    const product = products.find((p) => p.id === id);
    return sum + (product ? product.price * qty : 0);
  }, 0);
  const order = {
    id: `PO-${Date.now().toString().slice(-4)}`,
    items: cartEntries.reduce((a, [, qty]) => a + qty, 0),
    total: Number(total.toFixed(2)),
    status: '待支付',
    channel: destination,
    type: 'purchase',
  };
  state.orders.unshift(order);
  alert(`模拟提交订单：\n${JSON.stringify({ destination, notes, cart: cartEntries }, null, 2)}`);
  state.cart.clear();
  renderCart();
  renderStatusCards();
  renderProfileCenter();
}

function bindControls() {
  document.querySelector('#product-list').addEventListener('click', handleProductClick);
  document.querySelector('#cart').addEventListener('click', handleCartClick);
  document.querySelector('#favorites').addEventListener('click', (event) => {
    const { target } = event;
    if (target.dataset.action === 'remove-fav') {
      toggleFavorite(target.dataset.id);
    }
  });

  document.querySelector('#search').addEventListener('input', () => {
    renderProducts(filterAndSort());
  });

  document.querySelector('#sort').addEventListener('change', () => {
    renderProducts(filterAndSort());
  });

  document.querySelector('#clear-cart').addEventListener('click', () => {
    state.cart.clear();
    renderCart();
  });

  document.querySelector('#clear-fav').addEventListener('click', () => {
    state.favorites.clear();
    renderProducts(filterAndSort());
    renderFavorites();
  });

  document.querySelector('#checkout-btn').addEventListener('click', handleCheckout);

  document.querySelector('#cta-shop').addEventListener('click', () => {
    document.querySelector('#search').focus();
  });

  document.querySelector('#cta-favorites').addEventListener('click', () => {
    favoritesEl.scrollIntoView({ behavior: 'smooth' });
  });

  document.querySelector('#product-form').addEventListener('submit', handleProductForm);
  document.querySelector('#account-form').addEventListener('submit', handleAccountForm);
  document.querySelector('#admin-product-list').addEventListener('click', handleAdminProductList);
  document.querySelector('#account-list').addEventListener('click', handleAccountList);

  document.querySelector('#reset-product-form').addEventListener('click', () => {
    document.querySelector('#product-form').reset();
  });

  document.querySelector('#reset-account-form').addEventListener('click', () => {
    document.querySelector('#account-form').reset();
  });

  document.querySelector('#refresh-status').addEventListener('click', () => {
    renderStatusCards();
  });

  document.querySelector('#avatar').addEventListener('click', () => {
    if (state.userProfile.registered) {
      setView('profile');
      renderProfileCenter();
    } else {
      authStatusEl.textContent = '随机头像已分配，填写信息完成注册';
      setView('auth');
    }
  });

  document.querySelector('#go-home').addEventListener('click', () => setView('home'));
  document.querySelector('#back-to-home').addEventListener('click', () => setView('home'));
  document.querySelector('#back-home-from-profile').addEventListener('click', () => setView('home'));

  document.querySelector('#register-form').addEventListener('submit', handleRegister);
  document.querySelector('#profile-form').addEventListener('submit', handleProfileForm);

  document.querySelector('#to-user').addEventListener('click', () => {
    userPanel.hidden = false;
    adminPanel.hidden = true;
  });

  document.querySelector('#to-admin').addEventListener('click', () => {
    adminPanel.hidden = state.userProfile.role !== 'admin';
    userPanel.hidden = false;
    if (state.userProfile.role !== 'admin') {
      alert('当前身份为用户，切换为管理员后再试。');
    }
  });
}

function init() {
  renderProducts(products);
  renderCart();
  renderFavorites();
  renderAdminProducts();
  renderAccounts();
  renderStatusCards();
  renderAvatar();
  renderProfileCenter();
  bindControls();
}

init();
