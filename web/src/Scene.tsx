import { Canvas, type ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { createGlass } from "./glass";
import { journey, skyAt } from "./journey";
import { type Landscape, loadLandscape, pointAt, RELIEF } from "./landscape";
import { createTrail } from "./trail";

const COLOURS = /* glsl */ `
  vec3 lossColour(float h) {
    vec3 deep = vec3(0.106, 0.122, 0.659);
    vec3 magenta = vec3(0.878, 0.212, 0.549);
    vec3 lilac = vec3(0.718, 0.651, 0.949);
    vec3 ice = vec3(0.914, 0.933, 0.969);
    vec3 c = mix(deep, magenta, smoothstep(0.10, 0.44, h));
    c = mix(c, lilac, smoothstep(0.44, 0.68, h));
    return mix(c, ice, smoothstep(0.68, 0.95, h));
  }
`;

const TERRAIN_VERTEX = /* glsl */ `
  attribute float level;
  uniform float uRise;
  varying float vLevel;
  varying vec3 vWorld;
  varying vec3 vNormal;
  void main() {
    vLevel = level;
    vec3 p = position;
    p.y *= uRise;
    vNormal = normalize(vec3(normal.x * uRise, normal.y, normal.z * uRise));
    vWorld = p;
    gl_Position = projectionMatrix * viewMatrix * vec4(p, 1.0);
  }
`;

const TERRAIN_FRAGMENT = /* glsl */ `
  uniform vec3 uSky;
  uniform float uCurrent;
  uniform vec3 uBall;
  uniform float uReach;
  uniform float uFar;
  varying float vLevel;
  varying vec3 vWorld;
  varying vec3 vNormal;
  ${COLOURS}
  // Coverage of a line of the given width, in pixels, where value is a whole number.
  float contour(float value, float width) {
    float slope = max(fwidth(value), 1e-5);
    float away = abs(fract(value - 0.5) - 0.5) / slope;
    // Lines fade out where they would be closer together than the pixels.
    return (1.0 - smoothstep(width - 0.5, width + 0.5, away)) * (1.0 - smoothstep(0.15, 0.5, slope));
  }
  void main() {
    vec3 n = normalize(vNormal);
    vec3 view = normalize(cameraPosition - vWorld);
    vec3 colour = lossColour(vLevel);
    float light = dot(n, normalize(vec3(-0.5, 0.75, -0.45)));
    colour *= 0.74 + 0.40 * light;
    colour += 0.16 * pow(1.0 - max(dot(n, view), 0.0), 3.0);

    vec3 line = vLevel > 0.5 ? vec3(0.071, 0.063, 0.290) : vec3(0.914, 0.933, 0.969);
    // Lines close to the viewer step back, because text stands there.
    float away = distance(cameraPosition, vWorld);
    float calm = mix(0.2, 1.0, smoothstep(0.5, 0.85, away / uReach));
    colour = mix(colour, line, 0.20 * calm * contour(vLevel * 60.0, 0.5));
    colour = mix(colour, line, 0.50 * calm * contour(vLevel * 12.0, 0.8));

    // Every point on this line has the loss that the readout shows.
    float near = abs(vLevel - uCurrent) / max(fwidth(vLevel), 1e-5);
    colour = mix(colour, vec3(1.0), 0.95 * (1.0 - smoothstep(1.0, 2.2, near)));

    // The ball throws a shadow and a warm light on the ground around it.
    vec3 off = vWorld - uBall;
    float shadow = length(off.xz - vec2(0.16, 0.14));
    colour *= 1.0 - 0.45 * exp(-shadow * shadow * 16.0);
    colour += vec3(1.0, 0.62, 0.22) * 0.55 * exp(-dot(off, off) * 2.4);

    // The surface dissolves into the air long before it ends.
    float haze = 0.8 * smoothstep(9.0, 26.0, away);
    float gone = smoothstep(uFar * 0.55, uFar, away);
    // Beyond the first ridge the ground is partly air, so the title that stands
    // behind the landscape shows through.
    float air = 0.55 * smoothstep(1.05, 1.4, away / uReach);
    air = max(air, gone);
    gl_FragColor = vec4(mix(colour, uSky, max(haze * 0.8, gone)), 1.0 - air);
  }
`;

/** Camera around the current point: share of the path, distance, then the
 * angles above the ground and around the point, in degrees. The last two
 * numbers move the point right and down, as shares of the screen. */
const SHOTS = [
  [0, 10.5, 20, 208, 0.06, 0.12],
  [0.2, 8, 24, 186, 0.22, 0],
  [0.5, 7.5, 27, 122, 0.07, 0.36],
  [0.78, 7.5, 30, 150, 0.2, 0.06],
  [1, 9.5, 36, 196, 0.2, 0.05],
] as const;

function shotAt(share: number) {
  const next = Math.max(1, SHOTS.findIndex(([at]) => share <= at));
  const [a, b] = [SHOTS[next - 1]!, SHOTS[next]!];
  const f = THREE.MathUtils.smoothstep(share, a[0], b[0]);
  const mix = (i: 1 | 2 | 3 | 4 | 5) => a[i] + (b[i] - a[i]) * f;
  return { distance: mix(1), above: mix(2), around: mix(3), right: mix(4), down: mix(5) };
}

function useTerrain(land: Landscape, every: number) {
  return useMemo(() => {
    const count = Math.floor((land.size - 1) / every) + 1;
    const geometry = new THREE.PlaneGeometry(land.extent * 2, land.extent * 2, count - 1, count - 1);
    geometry.rotateX(-Math.PI / 2);
    const position = geometry.getAttribute("position") as THREE.BufferAttribute;
    const level = new Float32Array(position.count);
    for (let i = 0; i < position.count; i++) {
      const h = land.heights[Math.floor(i / count) * every * land.size + (i % count) * every]!;
      level[i] = h;
      position.setY(i, h * RELIEF);
    }
    geometry.setAttribute("level", new THREE.BufferAttribute(level, 1));
    geometry.computeVertexNormals();
    return geometry;
  }, [land, every]);
}

interface Ball {
  x: number;
  z: number;
  vx: number;
  vz: number;
  drop: number;
  age: number;
}

const BALLS = 24;
const LIFE = 9;
const RADIUS = 0.13;
const HERO_RADIUS = 0.27;

/** Moves a ball down the measured slope. Returns false once it is gone. */
function roll(ball: Ball, land: Landscape, dt: number): boolean {
  ball.age += dt;
  if (ball.drop > 0) {
    ball.drop = Math.max(0, ball.drop - dt * (2 + ball.age * 14));
    return true;
  }
  const e = 0.08;
  const slopeX = (land.height(ball.x + e, ball.z) - land.height(ball.x - e, ball.z)) / (2 * e);
  const slopeZ = (land.height(ball.x, ball.z + e) - land.height(ball.x, ball.z - e)) / (2 * e);
  const drag = Math.exp(-0.9 * dt);
  ball.vx = (ball.vx - 7 * slopeX * dt) * drag;
  ball.vz = (ball.vz - 7 * slopeZ * dt) * drag;
  ball.x += ball.vx * dt;
  ball.z += ball.vz * dt;
  return ball.age < LIFE && Math.max(Math.abs(ball.x), Math.abs(ball.z)) < land.extent * 0.95;
}

function World({ land, small }: { land: Landscape; small: boolean }) {
  const terrain = useTerrain(land, small ? 2 : 1);
  const { camera, gl, size } = useThree();
  const state = useRef({
    share: journey.share,
    rise: 0,
    time: 0,
    lean: { x: 0, y: 0 },
    balls: [] as Ball[],
  });
  const marker = useRef<THREE.Mesh>(null);
  const beads = useRef<THREE.InstancedMesh>(null);
  const balls = useRef<THREE.InstancedMesh>(null);
  const glass = useMemo(() => createGlass(gl), [gl]);
  const trail = useMemo(() => createTrail(land), [land]);
  // Built by hand, because a <shaderMaterial> copies its uniforms and would
  // not see the changes made on every frame.
  const ground = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: TERRAIN_VERTEX,
        fragmentShader: TERRAIN_FRAGMENT,
        uniforms: {
          uSky: { value: new THREE.Vector3() },
          uRise: { value: 0 },
          uCurrent: { value: 1 },
          uBall: { value: new THREE.Vector3() },
          uReach: { value: 10 },
          uFar: { value: 30 },
        },
        side: THREE.DoubleSide,
        transparent: true,
      }),
    [],
  );

  useEffect(() => {
    journey.drop = (x, z) => {
      const list = state.current.balls;
      if (list.length === BALLS) list.shift();
      list.push({ x, z, vx: 0, vz: 0, drop: 2.5, age: 0 });
    };
    return () => {
      journey.drop = () => {};
    };
  }, []);

  useFrame((_, delta) => {
    const now = state.current;
    // The first frame after a pause reports the whole pause.
    const dt = Math.min(delta, 1 / 30);
    now.time += dt;
    now.rise = Math.min(1, now.rise + dt / 2.4);
    now.share += (journey.share - now.share) * (1 - Math.exp(-5 * dt));
    now.lean.x += (journey.pointer.x - now.lean.x) * (1 - Math.exp(-2 * dt));
    now.lean.y += (journey.pointer.y - now.lean.y) * (1 - Math.exp(-2 * dt));

    const rise = 1 - (1 - now.rise) ** 4;
    const point = pointAt(land.path, now.share);
    const level = land.height(point.x, point.z);
    const [r, g, b] = skyAt(now.share);
    ground.uniforms.uSky!.value.set(r / 255, g / 255, b / 255);
    ground.uniforms.uRise!.value = rise;
    ground.uniforms.uCurrent!.value = level / RELIEF;
    trail.material.uniforms.uShare!.value = now.share;
    trail.material.uniforms.uTime!.value = now.time;
    trail.material.uniforms.uRise!.value = rise;

    const { distance, above, around, right, down } = shotAt(now.share);
    // The view drifts slowly and leans a little towards the pointer.
    const up = THREE.MathUtils.degToRad(above - now.lean.y * 1.5);
    const turn = THREE.MathUtils.degToRad(around + now.lean.x * 3 + Math.sin(now.time * 0.25) * 1.2);
    const reach = distance * (small ? 1.25 : 1) * (1 + 0.35 * (1 - rise));
    const x = point.x + reach * Math.cos(up) * Math.cos(turn);
    const z = point.z + reach * Math.cos(up) * Math.sin(turn);
    camera.position.set(x, Math.max(level + reach * Math.sin(up), land.height(x, z) + 1), z);
    camera.lookAt(point.x, level, point.z);
    // Keeps the current point clear of the text, which is on the left on wide
    // screens and at the bottom on narrow ones.
    ground.uniforms.uReach!.value = reach;
    const { width, height } = size;
    const lift = 0.22 * THREE.MathUtils.smoothstep(now.share, 0, 0.12);
    (camera as THREE.PerspectiveCamera).setViewOffset(
      width, height, small ? 0 : -width * right, height * (small ? lift : -down), width, height,
    );

    const matrix = new THREE.Matrix4();
    const place = (mesh: THREE.InstancedMesh, i: number, size: number, at: THREE.Vector3) => {
      matrix.makeScale(size, size, size).setPosition(at);
      mesh.setMatrixAt(i, matrix);
    };
    if (marker.current) {
      const size = HERO_RADIUS * THREE.MathUtils.smoothstep(now.rise, 0.25, 0.6);
      marker.current.position.set(point.x, level * rise + size * 0.92, point.z);
      marker.current.scale.setScalar(Math.max(size, 1e-4));
      ground.uniforms.uBall!.value.copy(marker.current.position);
    }
    if (beads.current) {
      land.beads.forEach((bead, i) => {
        // Steps appear one after another, and the ball takes them in as it passes.
        const shown = THREE.MathUtils.smoothstep(now.rise * 1.6 - bead.share * 0.6, 0.55, 0.8);
        const ahead = THREE.MathUtils.smoothstep(bead.share - now.share, 0.012, 0.05);
        const pulse = 1 + 0.35 * Math.max(0, Math.sin(now.time * 2.2 - bead.share * 26)) ** 8;
        const size = 0.042 * shown * ahead * pulse;
        const y = land.height(bead.x, bead.z) * rise + 0.05;
        place(beads.current!, i, Math.max(size, 1e-5), new THREE.Vector3(bead.x, y, bead.z));
      });
      beads.current.instanceMatrix.needsUpdate = true;
    }
    if (balls.current) {
      now.balls = now.balls.filter((ball) => roll(ball, land, dt));
      now.balls.forEach((ball, i) => {
        const size = RADIUS * Math.min(1, (LIFE - ball.age) * 2);
        const y = land.height(ball.x, ball.z) + size + ball.drop;
        place(balls.current!, i, size, new THREE.Vector3(ball.x, y, ball.z));
      });
      balls.current.count = now.balls.length;
      balls.current.instanceMatrix.needsUpdate = true;
    }
  });

  const onClick = (event: ThreeEvent<MouseEvent>) => {
    if (event.delta < 6) journey.drop(event.point.x, event.point.z);
  };

  return (
    <>
      <mesh geometry={terrain} material={ground} onClick={onClick} />
      <mesh geometry={trail.geometry} material={trail.material} renderOrder={1} />
      <instancedMesh
        ref={beads}
        args={[undefined, undefined, land.beads.length]}
        material={glass}
        frustumCulled={false}
      >
        <sphereGeometry args={[1, 16, 12]} />
      </instancedMesh>
      <mesh ref={marker} material={glass}>
        <sphereGeometry args={[1, 64, 48]} />
      </mesh>
      <instancedMesh
        ref={balls}
        args={[undefined, undefined, BALLS]}
        material={glass}
        frustumCulled={false}
      >
        <sphereGeometry args={[1, 32, 24]} />
      </instancedMesh>
    </>
  );
}

export default function Scene() {
  const [land, setLand] = useState<Landscape>();
  const small = window.innerWidth < 800;
  useEffect(() => {
    loadLandscape().then(setLand, (error) => console.error(error));
  }, []);
  if (!land) return null;
  return (
    <Canvas
      flat
      dpr={[1, small ? 1.5 : 1.75]}
      camera={{ fov: 42, near: 0.1, far: 80 }}
      gl={{ antialias: true, alpha: true }}
    >
      <World land={land} small={small} />
    </Canvas>
  );
}
