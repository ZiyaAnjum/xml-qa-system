// Small plain-JS helper for the search form and example query chips.
// Everything still works without JavaScript because Flask handles validation
// and search directly on the server.

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("search-form");
  const queryInput = document.getElementById("query-input");
  const clientError = document.getElementById("client-error");
  const chips = document.querySelectorAll(".chip");

  // Fill the search box and submit when the user clicks an example chip.
  chips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const sampleQuery = chip.getAttribute("data-query") || "";
      queryInput.value = sampleQuery;
      clientError.hidden = true;
      form.submit();
    });
  });

  // Hide the inline empty-query message as soon as the user starts typing.
  queryInput.addEventListener("input", () => {
    if (queryInput.value.trim().length > 0) {
      clientError.hidden = true;
    }
  });

  // Prevent submitting a blank query on the client for instant feedback.
  form.addEventListener("submit", (event) => {
    if (queryInput.value.trim() === "") {
      event.preventDefault();
      clientError.hidden = false;
      queryInput.focus();
    }
  });
});
