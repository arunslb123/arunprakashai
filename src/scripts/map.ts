import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

type Place = { name: string; lat: number; lon: number; color: string };

export function drawMap(element: HTMLElement) {
  const places: Place[] = JSON.parse(element.dataset.points!);
  const map = L.map(element, { scrollWheelZoom: false });
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', { maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(map);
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
