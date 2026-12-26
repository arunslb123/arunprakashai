import L from 'leaflet';
import leafletCss from 'leaflet/dist/leaflet.css?inline';

type Place = { name: string; lat: number; lon: number; color: string };

export function drawMap(element: HTMLElement) {
  // Added here, so that only a post with a map carries these styles. First in the page, so the site's own rules win.
  if (!document.querySelector('#leaflet-css')) document.head.prepend(Object.assign(document.createElement('style'), { id: 'leaflet-css', textContent: leafletCss }));
  const places: Place[] = JSON.parse(element.dataset.points!);
  const map = L.map(element, { scrollWheelZoom: false });
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors' }).addTo(map);
  for (const [index, { name, lat, lon, color }] of places.entries()) {
    const dot = document.createElement('div');
    dot.className = 'pin';
    dot.style.background = color;
    dot.textContent = String(index + 1);
    const label = document.createElement('span');
    label.textContent = name;
    L.marker([lat, lon], { icon: L.divIcon({ html: dot, className: '', iconSize: [26, 26] }), alt: name, title: name }).addTo(map).bindPopup(label);
  }
  map.fitBounds(L.latLngBounds(places.map(place => [place.lat, place.lon])), { padding: [40, 40], maxZoom: 14 });
}
