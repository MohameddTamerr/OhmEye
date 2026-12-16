(() => {
    const installation = Symbol.for("ohmeye.boardViewer");
    if (document[installation]) return;
    document[installation] = true;

    const viewerSelector = "[data-ohm-viewer]";
    const fullscreenSelector = "[data-ohm-fullscreen]";
    const viewers = new Map();
    const maxZoom = 16;
    const zoomStep = Math.SQRT2;

    function attach(viewer) {
        const viewport = viewer.querySelector("[data-board-viewport]");
        const stage = viewer.querySelector("[data-board-stage]");
        const image = viewer.querySelector("[data-board-image]");
        const zoomLevel = viewer.querySelector("[data-zoom-level]");
        const finding = viewer.querySelector("[data-finding-select]");
        const zoomOut = viewer.querySelector('[data-zoom-action="out"]');
        const zoomIn = viewer.querySelector('[data-zoom-action="in"]');
        if (!viewport || !stage || !image || !zoomLevel || !zoomOut || !zoomIn) return;

        const controller = new AbortController();
        const options = { signal: controller.signal };
        let zoom = 1;
        let center = [0.5, 0.5];
        let drag;

        const clampUnit = (value) => Math.max(0, Math.min(1, value));

        function rememberCenter() {
            const bounds = viewport.getBoundingClientRect();
            const picture = image.getBoundingClientRect();
            if (!picture.width || !picture.height) return;
            center = [
                clampUnit((bounds.left + viewport.clientLeft + viewport.clientWidth / 2 - picture.left) / picture.width),
                clampUnit((bounds.top + viewport.clientTop + viewport.clientHeight / 2 - picture.top) / picture.height),
            ];
        }

        function render() {
            const { naturalWidth, naturalHeight } = image;
            if (!naturalWidth || !naturalHeight || !viewport.clientWidth || !viewport.clientHeight) return;

            // Measure the viewport before scrollbars reduce the available room.
            const fitWidth = viewport.offsetWidth - 2 * viewport.clientLeft;
            const fitHeight = viewport.offsetHeight - 2 * viewport.clientTop;
            const fit = Math.min(fitWidth / naturalWidth, fitHeight / naturalHeight);
            const width = Math.max(1, Math.floor(naturalWidth * fit * zoom));
            const height = Math.max(1, Math.floor(naturalHeight * fit * zoom));
            viewer.setAttribute("data-enhanced", "");
            image.style.width = `${width}px`;
            image.style.height = `${height}px`;
            stage.style.width = `${width}px`;
            stage.style.height = `${height}px`;

            const bounds = viewport.getBoundingClientRect();
            const picture = image.getBoundingClientRect();
            viewport.scrollLeft += picture.left - bounds.left - viewport.clientLeft
                + width * center[0] - viewport.clientWidth / 2;
            viewport.scrollTop += picture.top - bounds.top - viewport.clientTop
                + height * center[1] - viewport.clientHeight / 2;

            const label = `${Math.round(zoom * 100)}%`;
            if (zoomLevel.textContent !== label) zoomLevel.textContent = label;
            zoomOut.disabled = zoom <= 1;
            zoomIn.disabled = zoom >= maxZoom;
        }

        function changeZoom(action) {
            if (action === "fit") {
                zoom = 1;
                center = [0.5, 0.5];
                if (finding) finding.selectedIndex = 0;
            } else {
                rememberCenter();
                zoom = Math.max(1, Math.min(maxZoom, zoom * (action === "in" ? zoomStep : 1 / zoomStep)));
            }
            render();
        }

        viewer.addEventListener("click", (event) => {
            const button = event.target.closest("[data-zoom-action]");
            if (button) changeZoom(button.dataset.zoomAction);
        }, options);

        finding?.addEventListener("change", () => {
            const { x, y, w, h } = finding.selectedOptions[0]?.dataset ?? {};
            if (x === undefined) {
                changeZoom("fit");
                return;
            }
            const box = [x, y, w, h].map(Number);
            if (!box.every(Number.isFinite) || box[2] <= 0 || box[3] <= 0) return;
            center = [clampUnit(box[0] + box[2] / 2), clampUnit(box[1] + box[3] / 2)];
            zoom = Math.min(maxZoom, Math.max(2, 1 / (4 * Math.max(box[2], box[3]))));
            render();
        }, options);

        viewport.addEventListener("keydown", (event) => {
            if (event.altKey || event.ctrlKey || event.metaKey) return;
            const action = { "+": "in", "=": "in", "-": "out", "0": "fit" }[event.key];
            if (!action) return;
            event.preventDefault();
            changeZoom(action);
        }, options);

        viewport.addEventListener("dragstart", (event) => event.preventDefault(), options);
        viewport.addEventListener("pointerdown", (event) => {
            if (event.pointerType !== "mouse" || event.button !== 0 || zoom <= 1) return;
            drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
            viewport.setPointerCapture(drag.id);
            viewport.setAttribute("data-panning", "");
        }, options);
        viewport.addEventListener("pointermove", (event) => {
            if (event.pointerId !== drag?.id) return;
            viewport.scrollLeft -= event.clientX - drag.x;
            viewport.scrollTop -= event.clientY - drag.y;
            drag.x = event.clientX;
            drag.y = event.clientY;
        }, options);
        viewport.addEventListener("lostpointercapture", () => {
            drag = undefined;
            viewport.removeAttribute("data-panning");
        }, options);
        viewport.addEventListener("scroll", rememberCenter, { ...options, passive: true });
        image.addEventListener("load", () => changeZoom("fit"), options);

        const resize = new ResizeObserver(render);
        resize.observe(viewport, { box: "border-box" });
        render();
        viewers.set(viewer, () => {
            controller.abort();
            resize.disconnect();
        });
    }

    function updateFullscreen() {
        const active = Boolean(document.fullscreenElement);
        const label = active ? "Exit full screen" : "Full screen";
        for (const button of document.querySelectorAll(fullscreenSelector)) {
            if (button.textContent.trim() !== label) button.textContent = label;
            button.setAttribute("aria-pressed", String(active));
        }
    }

    document.addEventListener("fullscreenchange", updateFullscreen);
    document.addEventListener("click", async (event) => {
        if (!event.target.closest(fullscreenSelector)) return;
        const status = document.querySelector("[data-ohm-fullscreen-status]");
        if (status) status.textContent = "";
        try {
            if (document.fullscreenElement) await document.exitFullscreen();
            else await document.documentElement.requestFullscreen();
        } catch {
            if (status) status.textContent = "Use your browser’s full screen command.";
        }
    });

    function refresh() {
        for (const [viewer, dispose] of viewers) {
            if (viewer.isConnected) continue;
            dispose();
            viewers.delete(viewer);
        }
        for (const viewer of document.querySelectorAll(viewerSelector)) {
            if (!viewers.has(viewer)) attach(viewer);
        }
        updateFullscreen();
    }

    new MutationObserver(refresh).observe(document.body, { childList: true, subtree: true });
    refresh();
})();
