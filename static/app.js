
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const browseButton = document.getElementById("browseButton");

const fileList = document.getElementById("fileList");
const fileCount = document.getElementById("fileCount");

const questionInput = document.getElementById("question");
const apiKeyInput = document.getElementById("apiKey");

const toggleKey = document.getElementById("toggleKey");
const askButton = document.getElementById("askButton");
const notice = document.getElementById("notice");

const results = document.getElementById("results");
const answerText = document.getElementById("answerText");
const references = document.getElementById("references");
const refCount = document.getElementById("refCount");


function showNotice(message, success = false) {
    notice.textContent = message;
    notice.classList.toggle("success", success);
    notice.hidden = false;
}


function hideNotice() {
    notice.hidden = true;
}


function formatSize(bytes) {
    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}


function createElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) {
        element.className = className;
    }

    if (text !== undefined) {
        element.textContent = text;
    }

    return element;
}


async function loadFiles() {
    try {
        const response = await fetch("/api/files");
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "دریافت فهرست فایل‌ها انجام نشد.");
        }

        renderFiles(data.files);

    } catch (error) {
        showNotice(error.message);
    }
}


function renderFiles(files) {
    fileList.replaceChildren();

    fileCount.textContent = `${files.length} فایل`;

    if (!files.length) {
        fileList.appendChild(
            createElement(
                "div",
                "empty-state",
                "هنوز فایلی بارگذاری نشده است."
            )
        );

        return;
    }

    files.forEach(file => {
        const item = createElement("div", "file-item");
        const info = createElement("div", "file-info");

        const icon = createElement("span", "pdf-icon", "▤");
        const details = createElement("div");

        const name = createElement("div", "file-name", file.name);
        const size = createElement(
            "div",
            "file-size",
            formatSize(file.size)
        );

        const deleteButton = createElement(
            "button",
            "delete-button",
            "×"
        );

        deleteButton.type = "button";
        deleteButton.title = "حذف فایل";

        deleteButton.addEventListener("click", () => {
            deleteFile(file.name);
        });

        details.append(name, size);
        info.append(icon, details);
        item.append(info, deleteButton);

        fileList.appendChild(item);
    });
}


async function uploadFiles(files) {
    const formData = new FormData();

    Array.from(files).forEach(file => {
        formData.append("files", file);
    });

    hideNotice();

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "آپلود فایل انجام نشد.");
        }

        renderFiles(data.files);

        if (data.errors && data.errors.length) {
            showNotice(data.errors.join(" | "));
        } else {
            showNotice("فایل‌ها با موفقیت بارگذاری شدند.", true);
        }

    } catch (error) {
        showNotice(error.message);
    }

    fileInput.value = "";
}


async function deleteFile(filename) {
    hideNotice();

    try {
        const response = await fetch("/api/delete", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                filename
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "حذف فایل انجام نشد.");
        }

        renderFiles(data.files);

        showNotice("فایل حذف شد.", true);

    } catch (error) {
        showNotice(error.message);
    }
}


function renderReferences(items) {
    references.replaceChildren();

    refCount.textContent = `${items.length} منبع`;

    items.forEach(item => {
        const card = createElement("article", "reference-card");
        const top = createElement("div", "reference-top");

        const source = createElement(
            "span",
            "source-name",
            `منبع ${item.rank} · ${item.file_name}`
        );

        const similarity = createElement(
            "span",
            "similarity",
            `${item.similarity}% شباهت`
        );

        const text = createElement(
            "div",
            "reference-text",
            item.text
        );

        text.dir = "rtl";
        text.lang = "fa";

        const meta = createElement(
            "div",
            "reference-meta",
            `صفحه ${item.page}`
        );

        top.append(source, similarity);
        card.append(top, text, meta);

        references.appendChild(card);
    });
}


async function askQuestion() {
    const question = questionInput.value.trim();
    const apiKey = apiKeyInput.value.trim();

    if (!question) {
        showNotice("لطفاً سؤال خود را وارد کنید.");
        return;
    }

    if (!apiKey) {
        showNotice("لطفاً Gemini API Key را وارد کنید.");
        return;
    }

    askButton.disabled = true;
    askButton.querySelector("span").textContent = "در حال پردازش...";
    hideNotice();

    results.hidden = true;

    try {
        const response = await fetch("/api/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "X-Gemini-Api-Key": apiKey
            },
            body: JSON.stringify({
                question
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "خطایی در دریافت پاسخ رخ داد.");
        }

        answerText.textContent = data.answer;
        answerText.dir = "auto";
        answerText.lang = "fa";

        renderReferences(data.references);

        results.hidden = false;

        results.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    } catch (error) {
        showNotice(error.message);

    } finally {
        askButton.disabled = false;
        askButton.querySelector("span").textContent = "دریافت پاسخ";
    }
}


browseButton.addEventListener("click", event => {
    event.stopPropagation();
    fileInput.click();
});


dropzone.addEventListener("click", () => {
    fileInput.click();
});


fileInput.addEventListener("change", () => {
    if (fileInput.files.length) {
        uploadFiles(fileInput.files);
    }
});


dropzone.addEventListener("dragover", event => {
    event.preventDefault();
    dropzone.classList.add("dragging");
});


dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragging");
});


dropzone.addEventListener("drop", event => {
    event.preventDefault();
    dropzone.classList.remove("dragging");

    if (event.dataTransfer.files.length) {
        uploadFiles(event.dataTransfer.files);
    }
});


toggleKey.addEventListener("click", () => {
    const isPassword = apiKeyInput.type === "password";

    apiKeyInput.type = isPassword ? "text" : "password";
    toggleKey.textContent = isPassword ? "مخفی کردن" : "نمایش";
});


askButton.addEventListener("click", askQuestion);


loadFiles();
