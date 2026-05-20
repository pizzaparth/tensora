// The look of the ball: polished metal that reflects the colours of the page.
import * as THREE from "three";

const SKY_FRAGMENT = /* glsl */ `
  varying vec3 vDirection;
  // A soft window of light around a direction.
  float lamp(vec3 d, vec3 at, float size, float blur) {
    return smoothstep(size, size + blur, dot(d, normalize(at)));
  }
  void main() {
    vec3 d = normalize(vDirection);
    vec3 colour = mix(vec3(0.10, 0.06, 0.42), vec3(0.95, 0.22, 0.52), smoothstep(-0.75, -0.02, d.y));
    colour = mix(colour, vec3(1.0, 0.66, 0.30), smoothstep(-0.12, 0.16, d.y));
    colour = mix(colour, vec3(0.80, 0.76, 1.0), smoothstep(0.12, 0.62, d.y));
    colour += 5.0 * lamp(d, vec3(-0.7, 0.75, -0.5), 0.90, 0.04);
    colour += 2.2 * lamp(d, vec3(0.9, 0.5, 0.3), 0.93, 0.05);
    colour += vec3(1.6, 0.9, 0.3) * lamp(d, vec3(0.1, 0.2, 1.0), 0.95, 0.05);
    gl_FragColor = vec4(colour, 1.0);
  }
`;

const SKY_VERTEX = /* glsl */ `
  varying vec3 vDirection;
  void main() {
    vDirection = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export function createGlass(renderer: THREE.WebGLRenderer): THREE.MeshPhysicalMaterial {
  const room = new THREE.Scene();
  const walls = new THREE.Mesh(
    new THREE.SphereGeometry(10, 48, 32),
    new THREE.ShaderMaterial({
      vertexShader: SKY_VERTEX,
      fragmentShader: SKY_FRAGMENT,
      side: THREE.BackSide,
    }),
  );
  room.add(walls);
  const generator = new THREE.PMREMGenerator(renderer);
  const envMap = generator.fromScene(room, 0.01).texture;
  generator.dispose();
  walls.geometry.dispose();
  walls.material.dispose();
  return new THREE.MeshPhysicalMaterial({
    color: "#ffdf9e",
    metalness: 1,
    roughness: 0.07,
    iridescence: 0.7,
    iridescenceIOR: 1.7,
    iridescenceThicknessMaximum: 380,
    clearcoat: 1,
    clearcoatRoughness: 0.03,
    envMap,
    envMapIntensity: 1.2,
  });
}
