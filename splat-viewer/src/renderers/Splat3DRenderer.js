import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import {
  SparkRenderer,
  SplatMesh,
  PackedSplats,
  setPackedSplat,
} from "@sparkjsdev/spark";

import { GaussianState } from "./GaussianState.js";

export class Splat3DRenderer {
  /**
   * @param {HTMLElement} container
   * @param {{ up?: "y" | "z" }} options  world up axis; our captured scenes are z-up
   */
  constructor(container, { up = "z" } = {}) {
    this.container = container;
    this.up = up === "y" ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#111318");

    this.camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
    this.camera.up.copy(this.up); // before OrbitControls, which reads it once

    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.spark = new SparkRenderer({
      renderer: this.renderer,
    });
    this.scene.add(this.spark);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;

    this.mesh = null;
    this.packed = null;
    this.state = null;
    this.bounds = null;

    this.resetCamera();
    this.resize();
  }

  get splatCount() {
    return this.state?.count ?? this.mesh?.numSplats ?? 0;
  }

  /** Frame the scene: look at its centre from the front, slightly above. */
  resetCamera() {
    const { center, radius } = this.bounds ?? {
      center: new THREE.Vector3(0, 0, 0),
      radius: 1,
    };
    // "Front" is -y for z-up scenes and +z for y-up scenes.
    const front = this.up.z ? new THREE.Vector3(0, -1, 0) : new THREE.Vector3(0, 0, 1);
    const offset = front.multiplyScalar(2.2 * radius).addScaledVector(this.up, 0.8 * radius);

    this.camera.near = radius / 100;
    this.camera.far = radius * 100;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(center).add(offset);
    this.controls.target.copy(center);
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
    this.state = null;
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

    const box = mesh.getBoundingBox(true);
    if (!box.isEmpty()) {
      const sphere = box.getBoundingSphere(new THREE.Sphere());
      this.bounds = { center: sphere.center, radius: Math.max(sphere.radius, 1e-3) };
      this.resetCamera();
    }
    return mesh;
  }

  /**
   * Apply one decoded update message (see networking/protocol.js): changes fields of
   * existing Gaussians in place and appends new ones, without rebuilding the mesh.
   * `fitCamera: false` keeps the camera where it is when a message resets the scene.
   */
  applyUpdate(update, { fitCamera = true } = {}) {
    if (!this.state) {
      this.clear();
      this.state = new GaussianState(Math.max(update.count, 1024));
      this.packed = new PackedSplats({ maxSplats: Math.max(update.count, 1024) });
      this.mesh = new SplatMesh({ packedSplats: this.packed });
      this.scene.add(this.mesh);
    }

    const firstFill = update.reset || this.state.count === 0;
    const changed = this.state.apply(update);

    this.packed.ensureSplats(this.state.count); // grows the texture when Gaussians are added
    this.packed.numSplats = this.state.count; // also shrinks it after a reset

    const write = (i) => this.writeSplat(i);
    for (let i = changed.added.from; i < changed.added.to; i++) write(i);
    if (changed.range) {
      for (let i = changed.range.from; i < changed.range.to; i++) write(i);
    } else if (changed.indices) {
      changed.indices.forEach(write);
    }

    this.packed.needsUpdate = true;
    this.mesh.updateVersion();

    if (fitCamera && firstFill && update.fields.position) {
      const b = this.state.bounds();
      if (b) {
        this.bounds = { center: new THREE.Vector3(...b.center), radius: b.radius };
        this.resetCamera();
      }
    }
  }

  writeSplat(i) {
    const { position: p, scale: s, rotation: q, opacity: o, color: c } = this.state.arrays;
    setPackedSplat(
      this.packed.packedArray,
      i,
      p[3 * i], p[3 * i + 1], p[3 * i + 2],
      s[3 * i], s[3 * i + 1], s[3 * i + 2],
      q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3],
      o[i],
      c[3 * i], c[3 * i + 1], c[3 * i + 2],
      this.packed.splatEncoding,
    );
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
