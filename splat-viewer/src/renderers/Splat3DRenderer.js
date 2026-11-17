import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  NewSparkRenderer,
  SplatMesh,
  PackedSplats,
} from "@sparkjsdev/spark";

export class Splat3DRenderer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#111318");

    this.camera = new THREE.PerspectiveCamera(
      60, 1, 0.01, 1000
    );

    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
    });

    this.renderer.setPixelRatio(
      Math.min(window.devicePixelRatio, 2)
    );

    container.appendChild(this.renderer.domElement);

    this.spark = new NewSparkRenderer({
      renderer: this.renderer,
    });
    this.scene.add(this.spark);

    this.controls = new OrbitControls(
      this.camera,
      this.renderer.domElement
    );
    this.controls.enableDamping = true;

    this.mesh = null;
    this.packed = null;
    this.dynamicCount = 0;

    this.center = new THREE.Vector3();
    this.scales = new THREE.Vector3();
    this.rotation = new THREE.Quaternion();
    this.color = new THREE.Color();

    this.resetCamera();
    this.resize();
  }

  resetCamera() {
    this.camera.position.set(0, 1, 5);
    this.controls.target.set(0, 1, 0);
    this.controls.update();
  }

  resize() {
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  clear() {
    if (this.mesh) {
      this.scene.remove(this.mesh);
      this.mesh.dispose();
      this.mesh = null;
    }

    this.packed = null;
    this.dynamicCount = 0;
  }

  async loadScene(url) {
    this.clear();

    const mesh = new SplatMesh({
      url,
      ...(url.toLowerCase().split("?")[0].endsWith(".rad")
        ? { paged: true }
        : { lod: true }),
    });

    this.mesh = mesh;
    this.scene.add(mesh);

    try {
      await mesh.initialized;
    } catch (error) {
      if (this.mesh === mesh) this.clear();
      throw error;
    }

    return mesh;
  }

  createDynamic(count) {
    this.clear();

    this.packed = new PackedSplats({
      maxSplats: count,
    });

    this.mesh = new SplatMesh({
      packedSplats: this.packed,
    });

    this.scene.add(this.mesh);
    this.dynamicCount = count;

    // Allocate placeholder Gaussians.
    for (let i = 0; i < count; i++) {
      this.packed.pushSplat(
        new THREE.Vector3(0, -100, 0),
        new THREE.Vector3(0.01, 0.01, 0.01),
        new THREE.Quaternion(),
        0,
        new THREE.Color(1, 1, 1)
      );
    }

    this.packed.needsUpdate = true;
  }

  updateDynamic(splats) {
    if (!Array.isArray(splats)) return;

    // For this prototype, splat count stays fixed.
    if (!this.packed || splats.length !== this.dynamicCount) {
      this.createDynamic(splats.length);
    }

    for (let i = 0; i < splats.length; i++) {
      const s = splats[i];

      this.center.fromArray(s.position);
      this.scales.fromArray(s.scale);

      // Quaternion order: [x, y, z, w]
      this.rotation.fromArray(s.rotation || [0, 0, 0, 1]);
      this.color.fromArray(s.color);

      this.packed.setSplat(
        i,
        this.center,
        this.scales,
        this.rotation,
        s.opacity ?? 1,
        this.color
      );
    }

    this.packed.needsUpdate = true;
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    this.clear();
    this.controls.dispose();
    this.spark.dispose?.();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}