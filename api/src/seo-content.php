<?php

/**
 * Server-rendered content for the per-URL HTML shell.
 *
 * `page.php` already emits a unique <head> per URL, but the Angular/React
 * bundle only fills <div id="root"> after JavaScript runs. Crawlers that do
 * not execute JS (and Google's first-wave rendering) therefore saw an empty
 * body on every page. This file renders the same content sources used by the
 * API — blog/learn markdown, product frontmatter, DB metadata — into semantic
 * HTML that is injected into #root before React hydrates. React replaces the
 * node on mount, so the client experience is unchanged.
 *
 * Keep the content sources in sync with:
 *   - api/src/helpers.php (parseFrontmatter, resolveBlogFile, productMeta, …)
 *   - api/src/blogs-routes.php / learn-routes.php / products-routes.php
 */

use League\CommonMark\GithubFlavoredMarkdownConverter;

function seoContentEscape(string $value): string
{
    return htmlspecialchars($value, ENT_QUOTES | ENT_SUBSTITUTE, "UTF-8");
}

function seoMarkdownHtml(string $markdown): string
{
    static $converter = null;

    if ($converter === null) {
        // Content is authored in-repo and trusted. Escaping raw HTML keeps the
        // server output consistent with react-markdown, which does not render
        // raw HTML either (no rehype-raw).
        $converter = new GithubFlavoredMarkdownConverter([
            "html_input" => "escape",
            "allow_unsafe_links" => false,
        ]);
    }

    return (string) $converter->convert($markdown);
}

function seoContentLink(string $href, string $label): string
{
    $href = trim($href);
    $safe =
        str_starts_with($href, "/") ||
        str_starts_with($href, "#") ||
        preg_match('#^https?://#i', $href) === 1;

    if (!$safe) {
        return seoContentEscape($label);
    }

    return '<a href="' .
        seoContentEscape($href) .
        '">' .
        seoContentEscape($label) .
        "</a>";
}

function seoChapterFallbackTitle(string $chapterId): string
{
    if (preg_match('/^ch\d+-(.*)$/', $chapterId, $m)) {
        return ucwords(trim(str_replace(["-", "_"], " ", $m[1])));
    }

    return ucwords(trim(str_replace(["-", "_"], " ", $chapterId)));
}

function seoSubjectFallbackTitle(string $folder): string
{
    if (preg_match('/^\d+-(.*)$/', $folder, $m)) {
        return ucwords(trim(str_replace(["-", "_"], " ", $m[1])));
    }

    return ucwords(trim(str_replace(["-", "_"], " ", $folder)));
}

/**
 * Blog rows ordered newest-first. Uses the DB when available and falls back to
 * the markdown folders so the shell still renders in degraded mode.
 *
 * @return array<int, array<string, string>>
 */
function seoBlogRows(?PDO $pdo, int $limit = 100): array
{
    if ($pdo) {
        try {
            $stmt = $pdo->prepare(
                "SELECT id, title, excerpt, date, read_time, md_file
                 FROM blog
                 WHERE deleted = 0
                 ORDER BY date DESC, id ASC
                 LIMIT ?",
            );
            $stmt->bindValue(1, max(1, $limit), PDO::PARAM_INT);
            $stmt->execute();
            $rows = $stmt->fetchAll();
            if (!empty($rows)) {
                return $rows;
            }
        } catch (PDOException) {
            // fall through to the file scan
        }
    }

    $rows = [];
    foreach (glob(BLOGS_DIR . "/*/blog.md") ?: [] as $file) {
        $id = basename(dirname($file));
        if (!validateId($id)) {
            continue;
        }
        $meta = parseFrontmatter((string) file_get_contents($file));
        $rows[] = [
            "id" => $id,
            "title" => (string) ($meta["title"] ?? ""),
            "excerpt" => (string) ($meta["excerpt"] ?? ""),
            "date" => (string) ($meta["date"] ?? ""),
            "read_time" => (string) ($meta["readTime"] ?? ""),
            "md_file" => $id . "/blog.md",
        ];
    }

    usort(
        $rows,
        fn (array $a, array $b): int => strcmp($b["date"], $a["date"]),
    );

    return array_slice($rows, 0, max(1, $limit));
}

/**
 * @return array<string, string>|null
 */
function seoBlogArticleData(?PDO $pdo, string $id): ?array
{
    if (!validateId($id)) {
        return null;
    }
    $id = basename($id);

    $row = null;
    if ($pdo) {
        try {
            $stmt = $pdo->prepare(
                "SELECT title, excerpt, date, read_time, md_file
                 FROM blog
                 WHERE id = ? AND deleted = 0",
            );
            $stmt->execute([$id]);
            $row = $stmt->fetch() ?: null;
        } catch (PDOException) {
            $row = null;
        }
    }

    $file = resolveBlogFile($id, $row["md_file"] ?? null);
    if ($file === null) {
        return null;
    }

    $meta = parseFrontmatter((string) file_get_contents($file));

    $title = trim((string) ($row["title"] ?? ""));
    if ($title === "") {
        $title = trim((string) ($meta["title"] ?? ""));
    }

    return [
        "title" => $title,
        "excerpt" => trim((string) ($row["excerpt"] ?? $meta["excerpt"] ?? "")),
        "date" => trim((string) ($row["date"] ?? $meta["date"] ?? "")),
        "readTime" => trim((string) ($row["read_time"] ?? $meta["readTime"] ?? "")),
        "content" => rewriteImageUrls((string) ($meta["content"] ?? ""), $id),
    ];
}

/**
 * @return array<int, array<string, string>>
 */
function seoLearnSubjectRows(?PDO $pdo): array
{
    if ($pdo) {
        try {
            $stmt = $pdo->query(
                "SELECT id, title, folder, thumbnail
                 FROM learn_subjects
                 ORDER BY sort_order DESC, id ASC",
            );
            $rows = $stmt->fetchAll();
            if (!empty($rows)) {
                return $rows;
            }
        } catch (PDOException) {
            // fall through to the file scan
        }
    }

    $rows = [];
    foreach (glob(LEARN_DIR . "/*", GLOB_ONLYDIR) ?: [] as $dir) {
        $folder = basename($dir);
        if ($folder === "" || str_starts_with($folder, "_")) {
            continue;
        }
        $rows[] = [
            "id" => strtolower($folder),
            "title" => seoSubjectFallbackTitle($folder),
            "folder" => $folder,
            "thumbnail" => "",
        ];
    }

    return $rows;
}

/**
 * @return array<string, mixed>|null
 */
function seoSubjectData(?PDO $pdo, string $id): ?array
{
    if (!validateId($id)) {
        return null;
    }
    $id = basename($id);

    $subject = null;
    if ($pdo) {
        try {
            $stmt = $pdo->prepare(
                "SELECT id, title, folder FROM learn_subjects WHERE id = ?",
            );
            $stmt->execute([$id]);
            $subject = $stmt->fetch() ?: null;
        } catch (PDOException) {
            $subject = null;
        }
    }

    if ($subject === null) {
        foreach (glob(LEARN_DIR . "/*", GLOB_ONLYDIR) ?: [] as $dir) {
            $folder = basename($dir);
            if (strtolower($folder) !== strtolower($id)) {
                continue;
            }
            $subject = [
                "id" => strtolower($folder),
                "title" => seoSubjectFallbackTitle($folder),
                "folder" => $folder,
            ];
            break;
        }
    }

    if ($subject === null) {
        return null;
    }

    $folder = safePathSegment((string) ($subject["folder"] ?? ""));
    if ($folder === null) {
        return null;
    }
    $subject["folder"] = $folder;

    $chapters = [];
    if ($pdo) {
        try {
            $stmt = $pdo->prepare(
                "SELECT chapter_id, title
                 FROM learn_chapters
                 WHERE subject_id = ?
                 ORDER BY sort_order ASC, id ASC",
            );
            $stmt->execute([$id]);
            $chapters = $stmt->fetchAll();
        } catch (PDOException) {
            $chapters = [];
        }
    }

    if (empty($chapters)) {
        $folderPath = LEARN_DIR . "/" . $subject["folder"];
        foreach (glob($folderPath . "/*.md") ?: [] as $file) {
            $chapterId = pathinfo($file, PATHINFO_FILENAME);
            $chapters[] = [
                "chapter_id" => $chapterId,
                "title" => seoChapterFallbackTitle($chapterId),
            ];
        }
        usort(
            $chapters,
            fn (array $a, array $b): int => strnatcasecmp(
                $a["chapter_id"],
                $b["chapter_id"],
            ),
        );
    }

    return [
        "id" => (string) $subject["id"],
        "title" => (string) $subject["title"],
        "folder" => (string) $subject["folder"],
        "chapters" => $chapters,
    ];
}

/**
 * @return array<string, string>|null
 */
function seoChapterData(
    ?PDO $pdo,
    string $subjectId,
    string $chapterId,
): ?array {
    if (!validateId($subjectId) || !validateId($chapterId)) {
        return null;
    }
    $subjectId = basename($subjectId);
    $chapterId = basename($chapterId);

    $row = null;
    if ($pdo) {
        try {
            $stmt = $pdo->prepare(
                "SELECT c.title, c.md_file, s.folder
                 FROM learn_chapters c
                 JOIN learn_subjects s ON s.id = c.subject_id
                 WHERE c.subject_id = ? AND c.chapter_id = ?",
            );
            $stmt->execute([$subjectId, $chapterId]);
            $row = $stmt->fetch() ?: null;
        } catch (PDOException) {
            $row = null;
        }
    }

    $folder = null;
    $file = null;

    if ($row !== null) {
        $folder = safePathSegment((string) ($row["folder"] ?? ""));
        $mdFile = safePathSegment((string) ($row["md_file"] ?? ""));
        if ($folder !== null && $mdFile !== null) {
            $candidate = LEARN_DIR . "/" . $folder . "/" . $mdFile;
            if (is_file($candidate)) {
                $file = $candidate;
            }
        }
    }

    if ($file === null) {
        foreach (glob(LEARN_DIR . "/*", GLOB_ONLYDIR) ?: [] as $dir) {
            $candidateFolder = safePathSegment(basename($dir));
            if (
                $candidateFolder === null ||
                strtolower($candidateFolder) !== strtolower($subjectId)
            ) {
                continue;
            }
            $folder = $candidateFolder;
            $candidate = $dir . "/" . $chapterId . ".md";
            if (is_file($candidate)) {
                $file = $candidate;
            }
            break;
        }
    }

    if ($file === null || $folder === null) {
        return null;
    }

    $meta = parseFrontmatter((string) file_get_contents($file));
    $title = trim((string) ($row["title"] ?? ""));
    if ($title === "") {
        $title = trim((string) ($meta["title"] ?? ""));
    }
    if ($title === "") {
        $title = seoChapterFallbackTitle($chapterId);
    }

    return [
        "title" => $title,
        "folder" => (string) $folder,
        "content" => rewriteLearnImageUrls(
            (string) ($meta["content"] ?? ""),
            (string) $folder,
        ),
    ];
}

/**
 * @return array<int, array<string, mixed>>
 */
function seoProductRows(): array
{
    $rows = [];
    foreach (glob(PRODUCTS_DIR . "/*", GLOB_ONLYDIR) ?: [] as $dir) {
        $meta = productMeta(basename($dir));
        if ($meta !== null) {
            $rows[] = $meta;
        }
    }

    usort(
        $rows,
        fn (array $a, array $b): int => strcasecmp(
            (string) $a["title"],
            (string) $b["title"],
        ),
    );

    return $rows;
}

function seoHomeHtml(?PDO $pdo, array $seo): string
{
    $html = '<main class="seo-fallback">';
    $html .= "<h1>" . seoContentEscape($seo["name"]) . "</h1>";
    $html .= "<p><strong>" . seoContentEscape($seo["title"]) . "</strong></p>";
    $html .=
        "<p>" . seoContentEscape($seo["description"]) . "</p>";

    $blogs = seoBlogRows($pdo, 5);
    if (!empty($blogs)) {
        $html .= "<section><h2>Recent writing</h2><ul>";
        foreach ($blogs as $blog) {
            $html .= "<li>";
            $html .= seoContentLink(
                "/blog/" . rawurlencode($blog["id"]),
                $blog["title"],
            );
            if ($blog["excerpt"] !== "") {
                $html .=
                    "<p>" . seoContentEscape($blog["excerpt"]) . "</p>";
            }
            $html .= "</li>";
        }
        $html .= "</ul></section>";
    }

    $subjects = seoLearnSubjectRows($pdo);
    if (!empty($subjects)) {
        $html .= "<section><h2>Learning tracks</h2><ul>";
        foreach (array_slice($subjects, 0, 8) as $subject) {
            $html .= "<li>";
            $html .= seoContentLink(
                "/learn/" . rawurlencode($subject["id"]),
                $subject["title"],
            );
            $html .= "</li>";
        }
        $html .= "</ul></section>";
    }

    $products = seoProductRows();
    if (!empty($products)) {
        $html .= "<section><h2>Projects</h2><ul>";
        foreach ($products as $product) {
            $html .= "<li>";
            $html .= seoContentLink(
                "/product/" . rawurlencode($product["id"]),
                $product["title"],
            );
            $html .= "</li>";
        }
        $html .= "</ul></section>";
    }

    $html .= "<nav><h2>Explore</h2><ul>";
    $html .= "<li>" . seoContentLink("/blog", "Blog") . "</li>";
    $html .= "<li>" . seoContentLink("/learn", "Learn") . "</li>";
    $html .= "<li>" . seoContentLink("/expo", "Expo") . "</li>";
    $html .= "<li>" . seoContentLink("/stats", "Stats") . "</li>";
    $html .= "</ul></nav>";

    return $html . "</main>";
}

function seoBlogListHtml(?PDO $pdo, array $seo): string
{
    $rows = seoBlogRows($pdo);

    $html = '<main class="seo-fallback">';
    $html .= "<h1>Blog</h1>";
    $html .=
        "<p>Articles by " .
        seoContentEscape($seo["name"]) .
        " on data engineering, AI, and software development.</p>";

    if (!empty($rows)) {
        $html .= "<ul>";
        foreach ($rows as $row) {
            $html .= "<li><article>";
            $html .= "<h2>" .
                seoContentLink(
                    "/blog/" . rawurlencode($row["id"]),
                    $row["title"],
                ) .
                "</h2>";
            if ($row["excerpt"] !== "") {
                $html .=
                    "<p>" . seoContentEscape($row["excerpt"]) . "</p>";
            }
            if ($row["date"] !== "") {
                $html .=
                    '<p><time datetime="' .
                    seoContentEscape($row["date"]) .
                    '">' .
                    seoContentEscape($row["date"]) .
                    "</time></p>";
            }
            $html .= "</article></li>";
        }
        $html .= "</ul>";
    }

    return $html . "</main>";
}

function seoBlogHtml(?PDO $pdo, string $id, array $seo): ?string
{
    $data = seoBlogArticleData($pdo, $id);
    if ($data === null) {
        return null;
    }

    $body = seoMarkdownHtml($data["content"]);

    $html = '<main class="seo-fallback">';
    if (!preg_match('/<h1\b/i', $body)) {
        $html .= "<h1>" . seoContentEscape($data["title"]) . "</h1>";
    }
    if ($data["excerpt"] !== "") {
        $html .= "<p>" . seoContentEscape($data["excerpt"]) . "</p>";
    }

    $meta = [];
    if ($data["date"] !== "") {
        $meta[] =
            '<time datetime="' .
            seoContentEscape($data["date"]) .
            '">' .
            seoContentEscape($data["date"]) .
            "</time>";
    }
    if ($data["readTime"] !== "") {
        $meta[] = seoContentEscape($data["readTime"]);
    }
    if (!empty($meta)) {
        $html .= "<p>" . implode(" · ", $meta) . "</p>";
    }

    $html .= "<article>" . $body . "</article>";
    $html .= "<p>" .
        seoContentLink("/blog", "Back to all articles") .
        "</p>";

    return $html . "</main>";
}

/**
 * Static Expo project list.
 *
 * Keep in sync with `ui/src/data/expo.ts`; the client renders this data
 * directly, so the server fallback must list the same projects.
 */
function expoProjectEntries(): array
{
    return [
        [
            "name" => "Guitarists",
            "description" =>
                "Open-source, offline-first desktop toolkit with tuner, metronome, tab editor, and songwriting notebook.",
            "appUrl" =>
                "https://github.com/shakeelansari63/Guitarists/releases",
            "codeUrl" => "https://github.com/shakeelansari63/Guitarists",
            "productPageUrl" => "/product/guitarists",
        ],
        [
            "name" => "NSE-Chatbot",
            "description" =>
                "AI-powered market assistant for NSE India with live quotes, trend analysis, sector searches, and company financial summaries.",
            "appUrl" => "https://nse-chatbot.azurewebsites.net/",
            "codeUrl" => "https://github.com/shakeelansari63/NSE-Chatbot",
            "productPageUrl" => "/product/nse-chatbot",
        ],
        [
            "name" => "Poke-Budgy",
            "description" =>
                "Minimalist, 100% offline Android budget manager with no sign-up or tracking, quick cash-flow tracking, and clear visual insights.",
            "appUrl" =>
                "https://play.google.com/store/apps/details?id=com.shakeelansari63.pokebudgy",
            "codeUrl" => "https://github.com/shakeelansari63/poke-budgy",
            "productPageUrl" => "/product/poke-budgy",
        ],
        [
            "name" => "MyTrA",
            "description" =>
                "My True Assistant. AI assistant for your mobile with power of MCP and Agents.",
            "codeUrl" => "https://github.com/shakeelansari63/MyTrA",
        ],
        [
            "name" => "Rocket-Invo",
            "description" =>
                "Free, open-source, offline desktop invoicing and inventory app for small businesses.",
            "appUrl" =>
                "https://github.com/shakeelansari63/Rocket-Invo/releases",
            "codeUrl" => "https://github.com/shakeelansari63/Rocket-Invo",
            "productPageUrl" => "/product/rocket-invo",
        ],
        [
            "name" => "SQLyser",
            "description" => "Analyse your SQL Queries.",
            "codeUrl" => "https://github.com/shakeelansari63/sqlyser",
        ],
        [
            "name" => "ShakeelAnsari.Me",
            "description" =>
                "Personal Portfolio App. Website written in PHP and React for Personal Portfolio showcase.",
            "codeUrl" => "https://github.com/shakeelansari63/ShakeelAnsari.Me",
        ],
    ];
}

function seoExpoHtml(array $seo): string
{
    $projects = expoProjectEntries();

    $html = '<main class="seo-fallback">';
    $html .= "<h1>Expo</h1>";
    $html .=
        "<p>Projects and experiments by " .
        seoContentEscape($seo["name"]) .
        ".</p>";

    if (!empty($projects)) {
        $html .= "<ul>";
        foreach ($projects as $project) {
            $name = (string) ($project["name"] ?? "");
            $description = (string) ($project["description"] ?? "");
            $productPageUrl = (string) ($project["productPageUrl"] ?? "");
            $codeUrl = (string) ($project["codeUrl"] ?? "");
            $appUrl = (string) ($project["appUrl"] ?? "");

            $primaryHref =
                $productPageUrl !== ""
                    ? $productPageUrl
                    : ($codeUrl !== ""
                        ? $codeUrl
                        : $appUrl);

            $html .= "<li><article>";
            if ($primaryHref !== "") {
                $html .=
                    "<h2>" .
                    seoContentLink($primaryHref, $name) .
                    "</h2>";
            } else {
                $html .= "<h2>" . seoContentEscape($name) . "</h2>";
            }

            if ($description !== "") {
                $html .=
                    "<p>" . seoContentEscape($description) . "</p>";
            }

            $links = [];
            if ($productPageUrl !== "") {
                $links[] = seoContentLink($productPageUrl, "Project page");
            }
            if ($appUrl !== "") {
                $links[] =
                    '<a href="' .
                    seoContentEscape($appUrl) .
                    '" rel="noopener noreferrer">Live</a>';
            }
            if ($codeUrl !== "") {
                $links[] =
                    '<a href="' .
                    seoContentEscape($codeUrl) .
                    '" rel="noopener noreferrer">Source</a>';
            }
            if (!empty($links)) {
                $html .= "<p>" . implode(" · ", $links) . "</p>";
            }

            $html .= "</article></li>";
        }
        $html .= "</ul>";
    }

    return $html . "</main>";
}

function seoLearnListHtml(?PDO $pdo, array $seo): string
{
    $subjects = seoLearnSubjectRows($pdo);

    $html = '<main class="seo-fallback">';
    $html .= "<h1>Learn</h1>";
    $html .=
        "<p>Tutorials and learning resources by " .
        seoContentEscape($seo["name"]) .
        ".</p>";

    if (!empty($subjects)) {
        $html .= "<ul>";
        foreach ($subjects as $subject) {
            $html .= "<li>" .
                seoContentLink(
                    "/learn/" . rawurlencode($subject["id"]),
                    $subject["title"],
                ) .
                "</li>";
        }
        $html .= "</ul>";
    }

    return $html . "</main>";
}

function seoSubjectHtml(?PDO $pdo, string $id, array $seo): ?string
{
    $data = seoSubjectData($pdo, $id);
    if ($data === null) {
        return null;
    }

    $html = '<main class="seo-fallback">';
    $html .= "<h1>" . seoContentEscape($data["title"]) . "</h1>";
    $html .=
        "<p>Tutorial chapters in " .
        seoContentEscape($data["title"]) .
        " by " .
        seoContentEscape($seo["name"]) .
        ".</p>";

    if (!empty($data["chapters"])) {
        $html .= "<ol>";
        foreach ($data["chapters"] as $chapter) {
            $href =
                "/learn/" .
                rawurlencode($data["id"]) .
                "/" .
                rawurlencode($chapter["chapter_id"]);
            $html .= "<li>" .
                seoContentLink($href, $chapter["title"]) .
                "</li>";
        }
        $html .= "</ol>";
    }

    return $html . "</main>";
}

function seoChapterHtml(
    ?PDO $pdo,
    string $subjectId,
    string $chapterId,
    array $seo,
): ?string {
    $data = seoChapterData($pdo, $subjectId, $chapterId);
    if ($data === null) {
        return null;
    }

    $body = seoMarkdownHtml($data["content"]);

    $html = '<main class="seo-fallback">';
    if (!preg_match('/<h1\b/i', $body)) {
        $html .= "<h1>" . seoContentEscape($data["title"]) . "</h1>";
    }
    $html .= "<article>" . $body . "</article>";
    $html .=
        "<p>Chapter from " .
        seoContentEscape($seo["name"]) .
        "'s " .
        seoContentEscape(seoSubjectFallbackTitle($subjectId)) .
        " tutorial series.</p>";
    $html .=
        "<p>" .
        seoContentLink(
            "/learn/" . rawurlencode(strtolower($subjectId)),
            "Back to the tutorial",
        ) .
        "</p>";

    return $html . "</main>";
}

function seoProductHtml(string $id, array $seo): ?string
{
    if (!validateId($id, '/^[a-zA-Z0-9_-]+$/')) {
        return null;
    }

    $product = productMeta($id);
    if ($product === null) {
        return null;
    }

    $content = str_replace(
        "](images/",
        "](/api/products/" . rawurlencode($id) . "/images/",
        (string) $product["content"],
    );
    $body = seoMarkdownHtml($content);

    $html = '<main class="seo-fallback">';
    if (!preg_match('/<h1\b/i', $body)) {
        $html .= "<h1>" . seoContentEscape($product["title"]) . "</h1>";
    }
    $html .= "<article>" . $body . "</article>";
    if ($product["description"] !== "") {
        $html .= "<p>" . seoContentEscape($product["description"]) . "</p>";
    }
    if (
        $product["image"] !== "" &&
        !preg_match('/<img\b/i', $body)
    ) {
        $html .=
            '<p><img src="' .
            seoContentEscape($product["image"]) .
            '" alt="' .
            seoContentEscape($product["title"]) .
            '" /></p>';
    }
    if (!empty($product["tags"])) {
        $html .=
            "<p>Tags: " .
            seoContentEscape(implode(", ", $product["tags"])) .
            "</p>";
    }
    $html .= "<p>" . seoContentLink("/expo", "Back to Expo") . "</p>";

    return $html . "</main>";
}

/**
 * Build the crawlable body for a resolved route. Returns "" when the route has
 * no useful fallback (admin) or when rendering fails — the shell must never
 * break the page over this enhancement.
 */
function seoFallbackBody(array $route, ?PDO $pdo, array $seo): string
{
    try {
        switch ($route["type"] ?? "404") {
            case "home":
                return seoHomeHtml($pdo, $seo);

            case "blog-list":
                return seoBlogListHtml($pdo, $seo);

            case "blog":
                return seoBlogHtml($pdo, (string) $route["id"], $seo) ??
                    "";

            case "expo":
                return seoExpoHtml($seo);

            case "product":
                return seoProductHtml((string) $route["id"], $seo) ?? "";

            case "learn":
                return seoLearnListHtml($pdo, $seo);

            case "subject":
                return seoSubjectHtml($pdo, (string) $route["id"], $seo) ??
                    "";

            case "chapter":
                return seoChapterHtml(
                    $pdo,
                    (string) $route["subject"],
                    (string) $route["chapter"],
                    $seo,
                ) ?? "";

            case "stats":
                return '<main class="seo-fallback"><h1>Stats</h1>' .
                    "<p>Analytics for the writing and learning content on this site.</p></main>";

            case "admin":
                return "";

            default:
                return '<main class="seo-fallback"><h1>Page Not Found</h1>' .
                    "<p>The page you requested could not be found. " .
                    seoContentLink("/", "Return home") .
                    ".</p></main>";
        }
    } catch (Throwable $error) {
        error_log("SEO fallback rendering failed: " . $error->getMessage());
        return "";
    }
}
