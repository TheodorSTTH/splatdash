import * as THREE from "three";
import { SparkRenderer, SplatMesh, PackedSplats } from "@sparkjsdev/spark";

// Renders the live ClipGStream stream (networking/LiveSplatStream.js): the stream's buffer *is* spark's packed
// splat array (16 bytes per splat), so a frame is one texture upload. The scene is rotated into a Y-up frame
// (hello.world_to_view). Free camera:
//   drag: look around    W A S D: move    Q / E or Space / C: down / up    Shift: faster    wheel: speed
//   1-9, 0: jump to rig camera 1-10 (more cameras: the camera menu)    R: back to the start view
export class LiveSplatRenderer {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#111318");
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.05, 500);
    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);

    this.root = new THREE.Group(); // world -> viewer frame
    this.scene.add(this.root);
    this.mesh = null;
    this.packed = null;
    this.hello = null;

    this.speed = 3; // units per second
    this.yaw = 0;
    this.pitch = 0;
    this.keys = new Set();
    this.lastT = performance.now();
    this.installControls();
    this.camera.position.set(0, 0, 5);
    this.resize();
  }

  setHello(hello) {
    this.hello = hello;
    const m = hello.world_to_view;
    const rot = new THREE.Matrix4().set(
      m[0][0], m[0][1], m[0][2], 0,
      m[1][0], m[1][1], m[1][2], 0,
      m[2][0], m[2][1], m[2][2], 0,
      0, 0, 0, 1
    );
    this.root.quaternion.setFromRotationMatrix(rot);
    this.resetCamera();
  }

  // stream buffer (Uint8Array, capacity * 16 bytes) -> a PackedSplats over the same memory
  setBuffer(buffer, capacityRows) {
    if (this.mesh) {
      this.root.remove(this.mesh);
      this.mesh.dispose();
    }
    const u32 = new Uint32Array(buffer.buffer, buffer.byteOffset, capacityRows * 4);
    this.packed = new PackedSplats({ packedArray: u32, numSplats: 0 });
    this.mesh = new SplatMesh({ packedSplats: this.packed });
    this.root.add(this.mesh);
  }

  updateSplats(rows) {
    if (!this.packed) return;
    this.packed.numSplats = rows;
    this.packed.needsUpdate = true;
    this.mesh.numSplats = rows;
    this.mesh.updateVersion();
  }

  cameraCount() {
    return this.hello?.cameras.length ?? 0;
  }

  goToCamera(i) {
    const c = this.hello?.cameras[i];
    if (!c) return;
    this.camera.fov = c.fovy;
    this.camera.updateProjectionMatrix();
    this.camera.position.fromArray(c.position);
    this.lookAlong(new THREE.Vector3().fromArray(c.forward));
  }

  resetCamera() {
    if (!this.hello) return;
    // behind the middle of the rig, looking at the scene centre
    const cams = this.hello.cameras;
    const mid = new THREE.Vector3();
    cams.forEach((c) => mid.add(new THREE.Vector3().fromArray(c.position)));
    mid.divideScalar(cams.length);
    const target = new THREE.Vector3().fromArray(this.hello.target);
    this.camera.fov = cams[0]?.fovy ?? 60;
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(mid);
    this.lookAlong(target.sub(mid));
  }

  lookAlong(dir) {
    dir = dir.clone().normalize();
    this.yaw = Math.atan2(-dir.x, -dir.z);
    this.pitch = Math.asin(THREE.MathUtils.clamp(dir.y, -1, 1));
    this.applyLook();
  }

  applyLook() {
    this.pitch = THREE.MathUtils.clamp(this.pitch, -1.55, 1.55);
    this.camera.quaternion.setFromEuler(new THREE.Euler(this.pitch, this.yaw, 0, "YXZ"));
  }

  installControls() {
    const el = this.renderer.domElement;
    el.tabIndex = 0;
    let drag = null;
    this.onPointerDown = (e) => {
      drag = { x: e.clientX, y: e.clientY };
      el.setPointerCapture(e.pointerId);
      el.focus();
    };
    this.onPointerMove = (e) => {
      if (!drag) return;
      const k = 0.0035 * (this.camera.fov / 60);
      this.yaw -= (e.clientX - drag.x) * k;
      this.pitch -= (e.clientY - drag.y) * k;
      drag = { x: e.clientX, y: e.clientY };
      this.applyLook();
    };
    this.onPointerUp = () => (drag = null);
    this.onWheel = (e) => {
      e.preventDefault();
      this.speed = THREE.MathUtils.clamp(this.speed * Math.exp(-e.deltaY * 0.001), 0.1, 50);
    };
    this.onKeyDown = (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (/^[0-9]$/.test(e.key)) {
        this.goToCamera(e.key === "0" ? 9 : Number(e.key) - 1);
        return;
      }
      if (e.key === "r" || e.key === "R") {
        this.resetCamera();
        return;
      }
      this.keys.add(e.code);
      if (e.code === "Space") e.preventDefault();
    };
    this.onKeyUp = (e) => this.keys.delete(e.code);
    this.onBlur = () => this.keys.clear();
    el.addEventListener("pointerdown", this.onPointerDown);
    el.addEventListener("pointermove", this.onPointerMove);
    el.addEventListener("pointerup", this.onPointerUp);
    el.addEventListener("wheel", this.onWheel, { passive: false });
    window.addEventListener("keydown", this.onKeyDown);
    window.addEventListener("keyup", this.onKeyUp);
    window.addEventListener("blur", this.onBlur);
  }

  move(dt) {
    const k = this.keys;
    const v = new THREE.Vector3(
      (k.has("KeyD") ? 1 : 0) - (k.has("KeyA") ? 1 : 0),
      (k.has("KeyE") || k.has("Space") ? 1 : 0) - (k.has("KeyQ") || k.has("KeyC") ? 1 : 0),
      (k.has("KeyS") ? 1 : 0) - (k.has("KeyW") ? 1 : 0)
    );
    if (v.lengthSq() === 0) return;
    const s = this.speed * (k.has("ShiftLeft") || k.has("ShiftRight") ? 4 : 1) * dt;
    const up = v.y;
    v.y = 0;
    v.applyQuaternion(this.camera.quaternion).multiplyScalar(s); // along the view (incl. pitch)
    this.camera.position.add(v);
    this.camera.position.y += up * s; // up / down: world vertical
  }

  resize() {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  render() {
    const now = performance.now();
    this.move(Math.min(0.1, (now - this.lastT) / 1000));
    this.lastT = now;
    this.renderer.render(this.scene, this.camera);
  }

  dispose() {
    const el = this.renderer.domElement;
    el.removeEventListener("pointerdown", this.onPointerDown);
    el.removeEventListener("pointermove", this.onPointerMove);
    el.removeEventListener("pointerup", this.onPointerUp);
    el.removeEventListener("wheel", this.onWheel);
    window.removeEventListener("keydown", this.onKeyDown);
    window.removeEventListener("keyup", this.onKeyUp);
    window.removeEventListener("blur", this.onBlur);
    if (this.mesh) this.mesh.dispose();
    this.spark.dispose?.();
    this.renderer.dispose();
    el.remove();
  }
}
