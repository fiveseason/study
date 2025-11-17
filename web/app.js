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

const state = {
  cart: new Map(),
  favorites: new Set(),
};

const productListEl = document.querySelector('#product-list');
const cartEl = document.querySelector('#cart');
const favoritesEl = document.querySelector('#favorites');

const metricStockEl = document.querySelector('#metric-stock');
const metricCartEl = document.querySelector('#metric-cart');
const metricFavEl = document.querySelector('#metric-fav');
const summaryCountEl = document.querySelector('#summary-count');
const summaryTotalEl = document.querySelector('#summary-total');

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
    cartEl.innerHTML = '<p class="muted">购物车为空，去挑选商品吧。</p>';
  }

  summaryCountEl.textContent = count;
  summaryTotalEl.textContent = `$${total.toFixed(2)}`;
  metricCartEl.textContent = count;
}

function renderFavorites() {
  favoritesEl.innerHTML = '';
  if (!state.favorites.size) {
    favoritesEl.innerHTML = '<p class="muted">暂无收藏。</p>';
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

  document.querySelector('#checkout-btn').addEventListener('click', () => {
    const payload = {
      destination: document.querySelector('#region').value,
      notes: document.querySelector('#notes').value,
      cart: Array.from(state.cart.entries()),
    };
    alert(`模拟提交订单：\n${JSON.stringify(payload, null, 2)}`);
  });

  document.querySelector('#cta-shop').addEventListener('click', () => {
    document.querySelector('#search').focus();
  });

  document.querySelector('#cta-favorites').addEventListener('click', () => {
    favoritesEl.scrollIntoView({ behavior: 'smooth' });
  });
}

function init() {
  renderProducts(products);
  renderCart();
  renderFavorites();
  bindControls();
}

init();
