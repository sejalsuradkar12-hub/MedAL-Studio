import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { Float, Line, OrbitControls, RoundedBox } from '@react-three/drei';
import * as THREE from 'three';

function detectWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return !!(
      window.WebGLRenderingContext &&
      (canvas.getContext('webgl2') || canvas.getContext('webgl'))
    );
  } catch {
    return false;
  }
}

function MedicalSliceStack({ reducedMotion }: { reducedMotion: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const texturePaths = useMemo(
    () => [
      '/assets/medical/brain_mri_slice_3.png',
      '/assets/medical/chest_xray_normal_1.png',
      '/assets/medical/ct_liver_slice.png',
    ],
    []
  );

  const textures = useMemo(() => {
    const loader = new THREE.TextureLoader();
    return texturePaths.map((p) => {
      const tex = loader.load(p);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    });
  }, [texturePaths]);

  useFrame((state) => {
    if (!groupRef.current || reducedMotion) return;
    groupRef.current.rotation.y = Math.sin(state.clock.elapsedTime * 0.25) * 0.28 - 0.3;
    groupRef.current.position.y = Math.sin(state.clock.elapsedTime * 0.5) * 0.08;
  });

  const nodes = useMemo(
    () => [
      new THREE.Vector3(-2.1, 0.9, -0.6),
      new THREE.Vector3(-1.4, -0.9, 0.5),
      new THREE.Vector3(1.6, 1.0, 0.4),
      new THREE.Vector3(2.0, -0.7, -0.5),
      new THREE.Vector3(0.0, 1.5, 0.2),
      new THREE.Vector3(0.1, -1.4, -0.3),
    ],
    []
  );

  const edges = useMemo(
    () => [
      [nodes[0], nodes[4]],
      [nodes[4], nodes[2]],
      [nodes[1], nodes[5]],
      [nodes[5], nodes[3]],
      [nodes[0], nodes[1]],
      [nodes[2], nodes[3]],
      [nodes[0], new THREE.Vector3(0, 0, 0)],
      [nodes[2], new THREE.Vector3(0, 0, 0)],
      [nodes[3], new THREE.Vector3(0, 0, 0)],
    ],
    [nodes]
  );

  return (
    <group ref={groupRef}>
      {/* Floating CT/MRI/X-ray imaging planes */}
      {[-0.85, 0, 0.85].map((zPos, i) => (
        <Float
          key={zPos}
          speed={reducedMotion ? 0 : 1.4}
          rotationIntensity={reducedMotion ? 0 : 0.12}
          floatIntensity={reducedMotion ? 0 : 0.2}
        >
          <group position={[i * 0.18 - 0.18, i * 0.06 - 0.06, zPos]}>
            <RoundedBox args={[1.95, 1.95, 0.04]} radius={0.04} smoothness={2}>
              <meshStandardMaterial
                color={i === 1 ? '#0ea5e9' : '#14b8a6'}
                transparent
                opacity={0.18}
                metalness={0.5}
                roughness={0.25}
              />
            </RoundedBox>
            <mesh position={[0, 0, 0.03]}>
              <planeGeometry args={[1.72, 1.72]} />
              <meshBasicMaterial
                map={textures[i]}
                transparent
                opacity={i === 1 ? 0.92 : 0.65}
              />
            </mesh>
          </group>
        </Float>
      ))}

      {/* Active Learning Network Graph Nodes */}
      {nodes.map((pos, idx) => (
        <mesh key={idx} position={pos}>
          <sphereGeometry args={[0.11, 20, 20]} />
          <meshStandardMaterial
            color={idx % 2 === 0 ? '#38bdf8' : '#2dd4bf'}
            emissive={idx % 2 === 0 ? '#0284c7' : '#0d9488'}
            emissiveIntensity={0.8}
          />
        </mesh>
      ))}

      {edges.map(([a, b], idx) => (
        <Line
          key={idx}
          points={[a, b]}
          color={idx % 2 === 0 ? '#38bdf8' : '#2dd4bf'}
          transparent
          opacity={0.45}
          lineWidth={1.3}
        />
      ))}

      {/* Subtle abstract voxel cluster */}
      {Array.from({ length: 14 }).map((_, i) => {
        const angle = (i / 14) * Math.PI * 2;
        const r = 2.4 + (i % 3) * 0.25;
        return (
          <mesh
            key={`vox-${i}`}
            position={[Math.cos(angle) * r, Math.sin(angle * 2) * 0.7, Math.sin(angle) * 1.1]}
          >
            <boxGeometry args={[0.09, 0.09, 0.09]} />
            <meshStandardMaterial color="#7dd3fc" transparent opacity={0.55} />
          </mesh>
        );
      })}
    </group>
  );
}

export function ThreeDHeroCanvas() {
  const [webglOk, setWebglOk] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);

  useEffect(() => {
    setWebglOk(detectWebGL());
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  if (!webglOk) {
    return (
      <div className="relative flex h-full w-full items-center justify-center overflow-hidden rounded-2xl border border-sky-500/20 bg-navy-900/90 p-6">
        <div className="grid grid-cols-3 gap-3 opacity-90">
          <img
            src="/assets/medical/brain_mri_slice_3.png"
            alt="Brain MRI Slice"
            className="h-36 w-36 rounded-lg border border-sky-400/30 object-cover"
          />
          <img
            src="/assets/medical/chest_xray_normal_1.png"
            alt="Chest X-Ray"
            className="h-36 w-36 rounded-lg border border-teal-400/40 object-cover"
          />
          <img
            src="/assets/medical/ct_liver_slice.png"
            alt="CT Slice"
            className="h-36 w-36 rounded-lg border border-sky-400/30 object-cover"
          />
        </div>
      </div>
    );
  }

  return (
    <div className="relative h-full w-full overflow-hidden rounded-2xl border border-sky-500/20 bg-gradient-to-br from-navy-950 via-navy-900 to-slate-900">
      <Canvas camera={{ position: [0, 0.2, 4.6], fov: 44 }} dpr={[1, 1.5]}>
        <ambientLight intensity={0.9} />
        <pointLight position={[4, 4, 5]} intensity={1.4} color="#38bdf8" />
        <pointLight position={[-4, -3, 3]} intensity={0.9} color="#14b8a6" />
        <MedicalSliceStack reducedMotion={reducedMotion} />
        <OrbitControls enableZoom={false} enablePan={false} autoRotate={!reducedMotion} autoRotateSpeed={0.5} />
      </Canvas>
      <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-lg bg-navy-950/75 px-3 py-1.5 text-[11px] text-sky-200 backdrop-blur">
        <span>3D Volumetric Slice & Active Query Graph</span>
        <span className="text-teal-300">Drag to inspect</span>
      </div>
    </div>
  );
}
