const canvas = document.getElementById("screen"), ctx = canvas.getContext("2d");
const player = document.getElementById("player");
let faces = [], timeline = [], stream = null, run = 0, count = 0, busy = false;

function showError(msg) { $("#error").text(msg).removeClass("d-none"); }
function clearError() { $("#error").addClass("d-none"); }

function send(url, data, done) {
  return $.ajax({ url, method: "POST", data, processData: false, contentType: false })
    .done(done)
    .fail(x => showError(x.status === 0 ? "Server not running." : (x.responseJSON?.detail || "Server error.")));
}

function draw(source) {
  canvas.width = source.videoWidth || source.width;
  canvas.height = source.videoHeight || source.height;
  ctx.drawImage(source, 0, 0);
  ctx.lineWidth = 3; ctx.font = "20px sans-serif";
  for (const f of faces) {
    const [x, y, w, h] = f.box;
    ctx.strokeStyle = ctx.fillStyle = f.name === "Unknown" ? "red" : "lime";
    ctx.strokeRect(x, y, w, h);
    ctx.fillText(`${f.name} ${f.distance ?? ""}`, x, Math.max(y - 6, 20));
  }
}

function stopAll() {
  run++; faces = []; timeline = []; busy = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null; player.pause(); player.srcObject = null; player.removeAttribute("src");
  $(player).addClass("d-none"); $("#status").text(""); clearError();
}

$("#image").on("change", function () {
  const file = this.files[0]; if (!file) return;
  stopAll();
  const img = new Image(), data = new FormData();
  data.append("file", file);
  img.onload = () => {
    const start = performance.now();
    send("/image", data, r => {
      faces = r.faces; draw(img);
      $("#status").text(`Latency ${Math.round(performance.now() - start)} ms`);
      if (!faces.length) showError("No face found.");
    });
  };
  img.src = URL.createObjectURL(file);
});

$("#video").on("change", function () {
  const file = this.files[0]; if (!file) return;
  stopAll();
  const data = new FormData();
  data.append("file", file); data.append("skip", $("#skip").val());
  $("#status").text("Processing the video, please wait...");
  const mine = run;
  send("/video", data, r => {
    if (mine !== run) return;
    timeline = r.frames;
    $("#status").text(`Model speed ${r.speed} FPS`);
    if (!timeline.some(f => f.faces.length)) showError("No face found.");
    player.src = URL.createObjectURL(file);
    player.onloadeddata = () => { $(player).removeClass("d-none"); player.play(); loop(mine); };
  });
});

$("#start").on("click", async () => {
  stopAll();
  try { stream = await navigator.mediaDevices.getUserMedia({ video: true }); }
  catch { return showError("Camera blocked or not available."); }
  player.srcObject = stream; await player.play(); loop(run);
});
$("#stop").on("click", stopAll);

function loop(mine) {
  if (mine !== run) return;
  if (stream) {
    const skip = Math.max(1, +$("#skip").val());
    if (count++ % skip === 0 && !busy) {       // every Nth frame only
      busy = true;
      const shot = document.createElement("canvas");
      shot.width = player.videoWidth; shot.height = player.videoHeight;
      shot.getContext("2d").drawImage(player, 0, 0);
      shot.toBlob(blob => {
        const data = new FormData(); data.append("file", blob, "frame.jpg");
        const start = performance.now();
        send("/image", data, r => {
          if (mine !== run) return;
          faces = r.faces;
          $("#status").text(`Latency ${Math.round(performance.now() - start)} ms` + (faces.length ? "" : " - no face found"));
        }).always(() => busy = false);
      }, "image/jpeg");
    }
  } else {
    const last = timeline.filter(f => f.time <= player.currentTime).pop();
    faces = last ? last.faces : [];
  }
  draw(player);
  requestAnimationFrame(() => loop(mine));
}

function loadPeople() {
  $.get("/gallery", r => {
    $("#people").empty();
    r.people.forEach(p => $("<li>").text(p).appendTo("#people"));
  }).fail(() => showError("Server not running."));
}

$("#enrol").on("click", () => {
  clearError();
  const name = $("#name").val().trim(), files = $("#photos")[0].files;
  if (!name || !files.length) return showError("Type a name and choose photos.");
  const data = new FormData(); data.append("name", name);
  for (const f of files) data.append("files", f);
  send("/enrol", data, r => { $("#status").text(`${r.name} enrolled from ${r.used} photos.`); loadPeople(); });
});
loadPeople();