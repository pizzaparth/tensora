// The path behind the ball: a ribbon of light that lies on the terrain.
import * as THREE from "three";
import type { Landscape } from "./landscape";

const ACROSS = 8;
const WIDTH = 0.46;

const VERTEX = /* glsl */ `
  attribute vec2 place;
  uniform float uRise;
  varying vec2 vPlace;
  void main() {
    vPlace = place;
    vec3 p = position;
    p.y *= uRise;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
  }
`;

const FRAGMENT = /* glsl */ `
  uniform float uShare;
  uniform float uTime;
  uniform float uLength;
  varying vec2 vPlace;
  void main() {
    float behind = (uShare - vPlace.x) * uLength;
    if (behind < 0.0) discard;
    // The tail gets thinner, cooler and fainter with distance.
    float near = exp(-behind * 0.55);
    float width = mix(0.24, 0.72, near);
    float r = abs(vPlace.y) / width;
    float core = 1.0 - smoothstep(0.12, 0.30, r);
    float glow = exp(-r * r * 3.2);
    // Light that runs along the ribbon towards the ball.
    float flow = 0.5 + 0.5 * sin(behind * 5.0 + uTime * 2.6);
    flow = pow(flow, 6.0) * smoothstep(0.0, 0.8, behind);
    vec3 ember = vec3(1.0, 0.42, 0.40);
    vec3 gold = vec3(1.0, 0.76, 0.25);
    vec3 white = vec3(1.0, 0.98, 0.90);
    vec3 colour = mix(ember, gold, smoothstep(0.05, 0.6, near));
    colour = mix(colour, white, core * (0.35 + 0.45 * near + 0.5 * flow));
    float alpha = max(core * (0.75 + 0.25 * near), glow * (0.22 + 0.5 * near + 0.25 * flow));
    alpha *= smoothstep(0.0, 0.05, vPlace.x) * (1.0 - smoothstep(0.92, 1.0, abs(vPlace.y)));
    gl_FragColor = vec4(colour, alpha);
  }
`;

export function createTrail(land: Landscape) {
  const { path } = land;
  const positions: number[] = [];
  const places: number[] = [];
  const index: number[] = [];
  let length = 0;
  path.forEach((point, i) => {
    const [a, b] = [path[Math.max(0, i - 3)]!, path[Math.min(path.length - 1, i + 3)]!];
    const run = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    const [sideX, sideZ] = [-(b.z - a.z) / run, (b.x - a.x) / run];
    if (i > 0) length += Math.hypot(point.x - path[i - 1]!.x, point.z - path[i - 1]!.z);
    for (let j = 0; j <= ACROSS; j++) {
      const across = (j / ACROSS) * 2 - 1;
      const x = point.x + sideX * across * WIDTH;
      const z = point.z + sideZ * across * WIDTH;
      positions.push(x, land.height(x, z) + 0.025, z);
      places.push(i / (path.length - 1), across);
      if (i > 0 && j > 0) {
        const k = i * (ACROSS + 1) + j;
        const below = k - ACROSS - 1;
        index.push(below - 1, below, k - 1, below, k, k - 1);
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("place", new THREE.Float32BufferAttribute(places, 2));
  geometry.setIndex(index);
  const material = new THREE.ShaderMaterial({
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    uniforms: {
      uShare: { value: 0 },
      uTime: { value: 0 },
      uRise: { value: 0 },
      uLength: { value: length },
    },
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
  });
  return { geometry, material };
}
