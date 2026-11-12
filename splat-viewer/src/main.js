
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { NewSparkRenderer, SplatMesh } from "@sparkjsdev/spark";

//create the Three.js scene
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111111);

//create a camera
const camera = new THREE.PerspectiveCamera(
  60,
  window.innerWidth / window.innerHeight,
  0.01,
  1000
);
camera.position.set(0, 0, 5);

//create the WebGL renderer
const renderer = new THREE.WebGLRenderer({
  antialias: false,
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

document.body.style.margin = "0";
document.body.appendChild(renderer.domElement);

//spark 2.0 rendering pipeline
const spark = new NewSparkRenderer({ renderer });
scene.add(spark);

//load a Gaussian splat scene
//.spz file and browser-generated LoD.
const splats = new SplatMesh({
  url: "/scene.spz",
  lod: true,
});

// .rad version:
// const splats = new SplatMesh({
//   url: "/scene-lod.rad",
//   paged: true,
// });

scene.add(splats);

//interactive camera controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);
controls.update();

//render every frame
renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

//browser resizing
window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
