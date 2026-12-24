// Small client-side helpers (the server re-validates everything).
document.addEventListener("DOMContentLoaded", function () {
  // Show chosen file name + size and block non-PDF / large files early
  document.querySelectorAll('input[type="file"][data-pdf]').forEach(function (input) {
    input.addEventListener("change", function () {
      const hint = document.getElementById(input.dataset.hint);
      const f = input.files[0];
      if (!f) { if (hint) hint.textContent = "No file selected"; return; }
      if (!f.name.toLowerCase().endsWith(".pdf")) {
        alert("Only PDF files are allowed."); input.value = ""; return;
      }
      if (f.size > 5 * 1024 * 1024) {
        alert("File is larger than 5 MB."); input.value = ""; return;
      }
      if (hint) hint.textContent = f.name + " (" + (f.size / 1024).toFixed(1) + " KB)";
    });
  });

  // Bootstrap form validation + disable button after submit
  document.querySelectorAll("form.needs-validation").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (!form.checkValidity()) { e.preventDefault(); e.stopPropagation(); }
      else {
        const btn = form.querySelector('button[type="submit"]');
        if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>Processing...'; }
      }
      form.classList.add("was-validated");
    });
  });

  // Fill the revoke modal with the chosen certificate ID
  const modal = document.getElementById("revokeModal");
  if (modal) {
    modal.addEventListener("show.bs.modal", function (ev) {
      const id = ev.relatedTarget.dataset.certid;
      document.getElementById("revokeCertLabel").textContent = id;
      document.getElementById("revokeForm").action = "/admin/revoke/" + encodeURIComponent(id);
    });
  }
  // Show / hide password
  const tgl = document.getElementById("togglePw");
  if (tgl) tgl.addEventListener("click", function () {
    const p = document.getElementById("password");
    p.type = p.type === "password" ? "text" : "password";
  });
});
