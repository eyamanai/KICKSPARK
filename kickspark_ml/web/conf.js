document.addEventListener("DOMContentLoaded", () => {
  const predictBtn = document.getElementById("predictBtn");
  if (!predictBtn) return;

  predictBtn.addEventListener("click", (event) => {
    event.preventDefault();
    // ✅ On pointe vers le bon fichier (le formulaire de diagnostic)
    window.location.href = "index2.html";
  });
});