// Mettre à jour la valeur de créativité affichée
document.getElementById("creativity").addEventListener("input", function () {
  document.getElementById("creativityValue").textContent = this.value;
});

// Gérer l'upload de fichiers
document.getElementById("uploadForm").addEventListener("submit", function (e) {
  e.preventDefault();
  const formData = new FormData();
  const files = document.getElementById("audioFiles").files;

  if (files.length === 0) {
    showStatus(
      "uploadStatus",
      "error",
      "Veuillez sélectionner au moins un fichier"
    );
    return;
  }

  for (let i = 0; i < files.length; i++) {
    formData.append("file", files[i]);
  }

  fetch("/upload", {
    method: "POST",
    body: formData,
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.error) {
        showStatus("uploadStatus", "error", data.error);
      } else {
        showStatus("uploadStatus", "success", data.success);
      }
    })
    .catch((error) => {
      showStatus("uploadStatus", "error", "Erreur lors de l'upload: " + error);
    });
});

// Prétraitement des données
document.getElementById("preprocessBtn").addEventListener("click", function () {
  preprocessData();
});

function preprocessData() {
  showStatus("preprocessStatus", "", "Prétraitement en cours...");

  fetch("/preprocess", {
    method: "POST",
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.error) {
        showStatus("preprocessStatus", "error", data.error);
      } else {
        showStatus("preprocessStatus", "success", data.success);
        // Recharger la page pour mettre à jour l'état des modèles
        setTimeout(() => {
          location.reload();
        }, 1500);
      }
    })
    .catch((error) => {
      showStatus(
        "preprocessStatus",
        "error",
        "Erreur lors du prétraitement: " + error
      );
    });
}

// Entraînement du modèle
document.getElementById("trainBtn").addEventListener("click", function () {
  trainModel();
});

function trainModel() {
  const epochs = document.getElementById("epochs").value;
  showStatus("trainStatus", "", "Lancement de l'entraînement...");

  const formData = new FormData();
  formData.append("epochs", epochs);

  fetch("/train", {
    method: "POST",
    body: formData,
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.error) {
        showStatus("trainStatus", "error", data.error);
      } else {
        showStatus("trainStatus", "success", data.success);
        document.getElementById("trainingProgress").classList.remove("hidden");

        // Polling pour la progression
        const progressInterval = setInterval(() => {
          fetch("/training_progress")
            .then((response) => response.json())
            .then((progress) => {
              const progressPercent = progress.training_progress;
              const currentEpoch = progress.current_epoch;
              const totalEpochs = progress.training_epochs;

              document.getElementById("progressFill").style.width =
                progressPercent + "%";
              document.getElementById(
                "progressText"
              ).textContent = `Epoch ${currentEpoch} sur ${totalEpochs}`;

              if (!progress.training_in_progress) {
                clearInterval(progressInterval);
                // Recharger la page pour mettre à jour l'état des modèles
                setTimeout(() => {
                  location.reload();
                }, 1000);
              }
            });
        }, 1000);
      }
    })
    .catch((error) => {
      showStatus(
        "trainStatus",
        "error",
        "Erreur lors de l'entraînement: " + error
      );
    });
}

// Fonction pour afficher les courbes d'apprentissage
function renderTrainingChart(historyData) {
  const ctx = document.getElementById("trainingChart").getContext("2d");
  const epochs = Array.from({ length: historyData.epochs }, (_, i) => i + 1);

  const datasets = [];

  // Ajouter la perte d'entraînement
  if (historyData.history.loss) {
    datasets.push({
      label: "Perte (entraînement)",
      data: historyData.history.loss,
      borderColor: "rgb(75, 192, 192)",
      tension: 0.1,
      yAxisID: "y",
    });
  }

  // Ajouter la perte de validation si disponible
  if (historyData.history.val_loss) {
    datasets.push({
      label: "Perte (validation)",
      data: historyData.history.val_loss,
      borderColor: "rgb(255, 99, 132)",
      tension: 0.1,
      yAxisID: "y",
    });
  }

  // Ajouter le MAE d'entraînement si disponible
  if (historyData.history.mae) {
    datasets.push({
      label: "MAE (entraînement)",
      data: historyData.history.mae,
      borderColor: "rgb(54, 162, 235)",
      tension: 0.1,
      yAxisID: "y1",
      hidden: true,
    });
  }

  // Ajouter le MAE de validation si disponible
  if (historyData.history.val_mae) {
    datasets.push({
      label: "MAE (validation)",
      data: historyData.history.val_mae,
      borderColor: "rgb(255, 159, 64)",
      tension: 0.1,
      yAxisID: "y1",
      hidden: true,
    });
  }

  new Chart(ctx, {
    type: "line",
    data: {
      labels: epochs,
      datasets: datasets,
    },
    options: {
      responsive: true,
      interaction: {
        mode: "index",
        intersect: false,
      },
      scales: {
        x: {
          title: {
            display: true,
            text: "Epochs",
          },
        },
        y: {
          type: "linear",
          display: true,
          position: "left",
          title: {
            display: true,
            text: "Perte",
          },
        },
        y1: {
          type: "linear",
          display: true,
          position: "right",
          title: {
            display: true,
            text: "MAE",
          },
          grid: {
            drawOnChartArea: false,
          },
        },
      },
    },
  });
}

// Charger et afficher l'historique d'entraînement au chargement de la page
document.addEventListener("DOMContentLoaded", function () {
  // Récupérer les données depuis l'attribut HTML
  const appDataElement = document.getElementById("appData");
  const historyJson = appDataElement.getAttribute("data-training-history");
  const modelLoaded =
    appDataElement.getAttribute("data-model-loaded") === "true";

  // Charger l'historique d'entraînement
  if (historyJson && historyJson !== "{}") {
    try {
      const historyData = JSON.parse(historyJson);
      renderTrainingChart(historyData);
    } catch (e) {
      console.error("Erreur lors du parsing des données d'historique:", e);
    }
  }

  // Mettre à jour l'état des boutons
  checkModelStatus();
});

// Fonction pour vérifier l'état du modèle
function checkModelStatus() {
  const appDataElement = document.getElementById("appData");
  const modelLoaded =
    appDataElement.getAttribute("data-model-loaded") === "true";
  const generateBtn = document.getElementById("generateBtn");

  generateBtn.disabled = !modelLoaded;
}

// Fonction pour rafraîchir les données d'entraînement
function refreshTrainingHistory() {
  fetch("/training_history")
    .then((response) => response.json())
    .then((data) => {
      if (!data.error) {
        renderTrainingChart(data);
      }
    })
    .catch((error) => {
      console.error("Erreur lors du chargement de l'historique:", error);
    });
}

function refreshTrainingChart() {
    showStatus('trainStatus', '', 'Actualisation du graphique...');
    
    fetch('/training_history')
        .then(response => response.json())
        .then(data => {
            if (!data.error) {
                // Recharger la page pour actualiser l'image
                location.reload();
            } else {
                showStatus('trainStatus', 'error', 'Erreur lors de l\'actualisation');
            }
        })
        .catch(error => {
            showStatus('trainStatus', 'error', 'Erreur lors de l\'actualisation: ' + error);
        });
}

// Génération de musique
document.getElementById("generateBtn").addEventListener("click", function () {
  generateMusic();
});

function generateMusic() {
  const length = document.getElementById("length").value;
  const creativity = document.getElementById("creativity").value;
  const tempo = document.getElementById("tempo").value;
  const modelName = document.getElementById("modelSelect")
    ? document.getElementById("modelSelect").value
    : "african_rhythm_model.h5";

  showStatus("generateStatus", "", "Génération en cours...");

  const formData = new FormData();
  formData.append("length", length);
  formData.append("creativity", creativity);
  formData.append("tempo", tempo);
  formData.append("model_name", modelName);

  fetch("/generate", {
    method: "POST",
    body: formData,
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.error) {
        showStatus("generateStatus", "error", data.error);
      } else {
        showStatus("generateStatus", "success", data.success);

        // Afficher le résultat audio
        const audioUrl = "/download/" + data.audio_file;
        document.getElementById("generatedAudio").src = audioUrl;
        document.getElementById("downloadLink").href = audioUrl;
        document.getElementById("audioResult").classList.remove("hidden");
      }
    })
    .catch((error) => {
      showStatus(
        "generateStatus",
        "error",
        "Erreur lors de la génération: " + error
      );
    });
}

// Afficher un message de statut
function showStatus(elementId, type, message) {
  const element = document.getElementById(elementId);
  element.textContent = message;
  element.classList.remove("hidden", "success", "error");

  if (type === "success") {
    element.classList.add("success");
  } else if (type === "error") {
    element.classList.add("error");
  }
}
