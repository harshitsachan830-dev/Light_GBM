import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function normalize(value, min, max) {
  return max === min ? 0.5 : (value - min) / (max - min);
}

const pointPalette = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED"];
const surfacePalette = ["#DC2626", "#F59E0B", "#10B981", "#2563EB"].map(
  (c) => new THREE.Color(c)
);

export default function DecisionSurface({ surface, points = [], height = 430 }) {
  const hostRef = useRef(null);
  const xLabelRef = useRef(null);
  const yLabelRef = useRef(null);
  const zLabelRef = useRef(null);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !surface) return undefined;

    let renderer;
    let animationFrame;
    let controls;
    try {
      const width = host.clientWidth || 640;
      const h = host.clientHeight || height;

      const scene = new THREE.Scene();
      scene.background = new THREE.Color("#FFFFFF");
      const camera = new THREE.PerspectiveCamera(38, width / h, 0.1, 60);
      camera.position.set(4.8, 3.8, 5.6);

      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(width, h);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      host.innerHTML = "";
      host.appendChild(renderer.domElement);

      scene.add(new THREE.HemisphereLight("#ffffff", "#cbd5e1", 2.0));
      const key = new THREE.DirectionalLight("#ffffff", 1.5);
      key.position.set(3, 6, 4);
      scene.add(key);

      const xValues = surface.x_values;
      const yValues = surface.y_values;
      const zValues = surface.z_values;
      const rows = yValues.length;
      const cols = xValues.length;
      const flatZ = zValues.flat();
      const minZ = Math.min(...flatZ);
      const maxZ = Math.max(...flatZ);
      const xMin = xValues[0];
      const xMax = xValues.at(-1);
      const yMin = yValues[0];
      const yMax = yValues.at(-1);

      const geometry = new THREE.BufferGeometry();
      const positions = [];
      const colors = [];
      const indices = [];

      for (let r = 0; r < rows; r += 1) {
        for (let c = 0; c < cols; c += 1) {
          const val = zValues[r][c];
          const shade = normalize(val, minZ, maxZ);
          positions.push(
            (normalize(xValues[c], xMin, xMax) - 0.5) * 4,
            (shade - 0.5) * 1.8,
            (normalize(yValues[r], yMin, yMax) - 0.5) * 4
          );
          const cp = shade * (surfacePalette.length - 1);
          const ci = Math.min(Math.floor(cp), surfacePalette.length - 2);
          const color = surfacePalette[ci]
            .clone()
            .lerp(surfacePalette[ci + 1], cp - ci);
          colors.push(color.r, color.g, color.b);
          const idx = r * cols + c;
          if (r < rows - 1 && c < cols - 1) {
            indices.push(idx, idx + cols, idx + 1, idx + 1, idx + cols, idx + cols + 1);
          }
        }
      }

      geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
      geometry.setIndex(indices);
      geometry.computeVertexNormals();

      const mesh = new THREE.Mesh(
        geometry,
        new THREE.MeshStandardMaterial({
          vertexColors: true,
          side: THREE.DoubleSide,
          roughness: 0.5,
          metalness: 0.05,
        })
      );
      scene.add(mesh);

      // Subtle wireframe overlay for tree-step readability
      const wire = new THREE.LineSegments(
        new THREE.WireframeGeometry(geometry),
        new THREE.LineBasicMaterial({ color: "#0f172a", transparent: true, opacity: 0.12 })
      );
      scene.add(wire);

      // Light-theme floor grid
      const grid = new THREE.GridHelper(4, 10, "#94a3b8", "#e2e8f0");
      grid.position.y = -0.95;
      scene.add(grid);

      // Colored X, Y, Z axes with arrowhead cones
      const origin = new THREE.Vector3(-2, -0.95, -2);
      const axisLen = 4.4;
      const addAxis = (dir, color, rotAxis, rotAngle) => {
        const end = origin.clone().addScaledVector(dir, axisLen);
        const lg = new THREE.BufferGeometry().setFromPoints([origin, end]);
        scene.add(new THREE.Line(lg, new THREE.LineBasicMaterial({ color })));
        const cone = new THREE.Mesh(
          new THREE.ConeGeometry(0.08, 0.22, 12),
          new THREE.MeshBasicMaterial({ color })
        );
        cone.position.copy(end);
        if (rotAxis === "z") cone.rotation.z = rotAngle;
        if (rotAxis === "x") cone.rotation.x = rotAngle;
        scene.add(cone);
        return origin.clone().addScaledVector(dir, axisLen + 0.35);
      };

      const xTip = addAxis(new THREE.Vector3(1, 0, 0), "#DC2626", "z", -Math.PI / 2);
      const zTip = addAxis(new THREE.Vector3(0, 1, 0), "#2563EB", null, 0); // Vertical height = predicted Z
      const yTip = addAxis(new THREE.Vector3(0, 0, 1), "#059669", "x", Math.PI / 2);

      // Overlaid data points
      if (points.length) {
        const pPos = [];
        const pCol = [];
        const labelMap = new Map();
        points.forEach((pt) => {
          const xr = normalize(pt.x, xMin, xMax);
          const yr = normalize(pt.y, yMin, yMax);
          const gc = Math.max(0, Math.min(cols - 1, Math.round(xr * (cols - 1))));
          const gr = Math.max(0, Math.min(rows - 1, Math.round(yr * (rows - 1))));
          const lvl = normalize(zValues[gr][gc], minZ, maxZ);
          pPos.push((xr - 0.5) * 4, (lvl - 0.5) * 1.8 + 0.06, (yr - 0.5) * 4);
          if (!labelMap.has(pt.label)) {
            labelMap.set(pt.label, new THREE.Color(pointPalette[labelMap.size % pointPalette.length]));
          }
          const col = labelMap.get(pt.label);
          pCol.push(col.r, col.g, col.b);
        });
        const pg = new THREE.BufferGeometry();
        pg.setAttribute("position", new THREE.Float32BufferAttribute(pPos, 3));
        pg.setAttribute("color", new THREE.Float32BufferAttribute(pCol, 3));
        scene.add(new THREE.Points(pg, new THREE.PointsMaterial({ size: 0.14, vertexColors: true })));
      }

      controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.target.set(0, 0, 0);
      controls.minDistance = 3.5;
      controls.maxDistance = 14;

      const proj = new THREE.Vector3();
      const placeLabel = (el, vec) => {
        if (!el || !renderer) return;
        proj.copy(vec).project(camera);
        if (proj.z > 1) {
          el.style.display = "none";
          return;
        }
        const cw = renderer.domElement.clientWidth;
        const ch = renderer.domElement.clientHeight;
        el.style.display = "block";
        el.style.transform = `translate(-50%, -50%) translate(${(proj.x * 0.5 + 0.5) * cw}px, ${(-proj.y * 0.5 + 0.5) * ch}px)`;
      };

      const resizeObserver = new ResizeObserver(() => {
        const nw = host.clientWidth;
        const nh = host.clientHeight;
        if (!nw || !nh) return;
        camera.aspect = nw / nh;
        camera.updateProjectionMatrix();
        renderer.setSize(nw, nh);
      });
      resizeObserver.observe(host);

      const animate = () => {
        controls.update();
        renderer.render(scene, camera);
        placeLabel(xLabelRef.current, xTip);
        placeLabel(yLabelRef.current, yTip);
        placeLabel(zLabelRef.current, zTip);
        animationFrame = window.requestAnimationFrame(animate);
      };
      animate();

      return () => {
        window.cancelAnimationFrame(animationFrame);
        resizeObserver.disconnect();
        controls.dispose();
        geometry.dispose();
        renderer.dispose();
      };
    } catch {
      return undefined;
    }
  }, [points, surface, height]);

  if (!surface) {
    return (
      <div className="empty-state" style={{ minHeight: 280 }}>
        Train a model with at least 2 numeric features to render the 3D response surface.
      </div>
    );
  }

  return (
    <div style={{ position: "relative", height, width: "100%" }}>
      <div className="surface-viewport" ref={hostRef} style={{ height: "100%" }} />
      <div ref={xLabelRef} style={axisPillStyle("#FEF2F2", "#DC2626", "#FCA5A5")}>
        {surface.x_feature} [X-Axis]
      </div>
      <div ref={yLabelRef} style={axisPillStyle("#ECFDF5", "#059669", "#6EE7B7")}>
        {surface.y_feature} [Y-Axis]
      </div>
      <div ref={zLabelRef} style={axisPillStyle("#EFF6FF", "#2563EB", "#93C5FD")}>
        {surface.z_label} [Z-Axis]
      </div>
      <div
        style={{
          position: "absolute",
          bottom: 10,
          left: 10,
          display: "flex",
          gap: 6,
          flexWrap: "wrap",
          pointerEvents: "none",
        }}
      >
        <span className="badge badge-red">X-Axis: {surface.x_feature}</span>
        <span className="badge badge-green">Y-Axis: {surface.y_feature}</span>
        <span className="badge badge-blue">Z-Axis: {surface.z_label}</span>
      </div>
    </div>
  );
}

function axisPillStyle(bg, color, border) {
  return {
    position: "absolute",
    top: 0,
    left: 0,
    display: "none",
    pointerEvents: "none",
    background: bg,
    color,
    border: `1px solid ${border}`,
    padding: "2px 8px",
    borderRadius: 6,
    fontSize: 10.5,
    fontWeight: 700,
    whiteSpace: "nowrap",
    boxShadow: "0 1px 4px rgba(15,23,42,0.12)",
  };
}
