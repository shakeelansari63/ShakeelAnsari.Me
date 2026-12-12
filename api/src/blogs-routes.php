<?php

use Psr\Http\Message\ResponseInterface as Response;
use Psr\Http\Message\ServerRequestInterface as Request;
use Slim\App;

return function (App $app, ?PDO $pdo) {
    $app->get("/blogs", function (Request $request, Response $response) use (
        $pdo,
    ) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }

        $params = $request->getQueryParams();
        $page = max(1, (int) ($params["page"] ?? 1));
        $limit = max(1, min(50, (int) ($params["limit"] ?? 5)));

        try {
            $countStmt = $pdo->query(
                "SELECT COUNT(*) FROM blog WHERE deleted = 0",
            );
            $total = (int) $countStmt->fetchColumn();
        } catch (PDOException $e) {
            return jsonResponse($response, ["error" => "Database error"], 500);
        }

        $blogs = [];
        if ($total > 0) {
            $offset = ($page - 1) * $limit;
            $stmt = $pdo->prepare(
                'SELECT id, title, excerpt, date, read_time, tags, banner_image, views, likes
                 FROM blog
                 WHERE deleted = 0
                 ORDER BY date DESC, id ASC
                 LIMIT ? OFFSET ?',
            );
            $stmt->execute([$limit, $offset]);

            foreach ($stmt as $row) {
                $blogs[] = [
                    "id" => $row["id"],
                    "title" => $row["title"],
                    "excerpt" => $row["excerpt"],
                    "date" => $row["date"],
                    "readTime" => $row["read_time"],
                    "tags" => json_decode($row["tags"] ?? "[]", true),
                    "bannerImage" => resolveBlogBanner($row["id"], $row["banner_image"] ?? ""),
                    "views" => (int) $row["views"],
                    "likes" => (int) $row["likes"],
                ];
            }
        }

        $totalPages = $total > 0 ? (int) ceil($total / $limit) : 1;

        return jsonResponse($response, [
            "data" => $blogs,
            "page" => $page,
            "limit" => $limit,
            "total" => $total,
            "totalPages" => $totalPages,
        ]);
    });

    $app->get("/blogs/{id}/content", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        $id = basename($args["id"]);
        if (!validateId($id)) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }

        $mdFile = null;
        if ($pdo) {
            $stmt = $pdo->prepare("SELECT md_file FROM blog WHERE id = ?");
            $stmt->execute([$id]);
            $row = $stmt->fetch();
            if ($row && !empty($row["md_file"])) {
                $mdFile = $row["md_file"];
            }
        }

        $file = resolveBlogFile($id, $mdFile);

        if ($file === null) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }

        $raw = file_get_contents($file);
        $meta = parseFrontmatter($raw);

        return jsonResponse($response, [
            "content" => rewriteImageUrls($meta["content"], $id),
        ]);
    });

    $app->get("/blogs/{id}", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        $id = basename($args["id"]);

        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }

        $stmt = $pdo->prepare(
            "SELECT id, title, excerpt, date, read_time, tags, banner_image, views, likes FROM blog WHERE id = ? AND deleted = 0",
        );
        $stmt->execute([$id]);
        $row = $stmt->fetch();

        if (!$row) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }

        $bannerImage = resolveBlogBanner(
            $row["id"],
            $row["banner_image"] ?? "",
        );
        $seo = seoDefaults();
        $seo["title"] = $row["title"] . " — " . $seo["name"];
        $seo["canonical"] = $seo["domain"] . "/blog/" . rawurlencode($id);
        $seo["type"] = "article";
        $jsonLdImage = $bannerImage;
        if ($jsonLdImage !== "" && strpos($jsonLdImage, "://") === false) {
            $jsonLdImage = $seo["domain"] . $jsonLdImage;
        }
        $jsonLd = jsonLdBlogPosting($seo, [
            "title" => $row["title"],
            "excerpt" => $row["excerpt"] ?? "",
            "date" => $row["date"] ?? "",
            "image" => $jsonLdImage,
            "canonical" => $seo["canonical"],
        ]);

        return jsonResponse($response, [
            "id" => $row["id"],
            "title" => $row["title"],
            "excerpt" => $row["excerpt"],
            "date" => $row["date"],
            "readTime" => $row["read_time"],
            "tags" => json_decode($row["tags"] ?? "[]", true),
            "bannerImage" => $bannerImage,
            "views" => (int) $row["views"],
            "likes" => (int) $row["likes"],
            "jsonLd" => $jsonLd,
        ]);
    });

    $app->get("/blogs/{id}/related", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }
        $id = basename($args["id"]);

        $stmt = $pdo->prepare("SELECT tags FROM blog WHERE id = ? AND deleted = 0");
        $stmt->execute([$id]);
        $row = $stmt->fetch();

        if (!$row) {
            return jsonResponse($response, ["data" => []]);
        }

        $tagsJson = $row["tags"] ?? "[]";
        $related = [];

        if ($tagsJson !== "[]" && $tagsJson !== "null") {
            $stmt = $pdo->prepare(
                "SELECT id, title, excerpt, date, read_time
                 FROM blog
                 WHERE deleted = 0
                   AND id != ?
                   AND JSON_OVERLAPS(tags, ?)
                 ORDER BY RAND()
                 LIMIT 3",
            );
            $stmt->execute([$id, $tagsJson]);

            foreach ($stmt as $r) {
                $related[] = [
                    "id" => $r["id"],
                    "title" => $r["title"],
                    "excerpt" => $r["excerpt"],
                    "date" => $r["date"],
                    "readTime" => $r["read_time"],
                ];
            }
        }

        if (empty($related)) {
            $stmt = $pdo->prepare(
                "SELECT id, title, excerpt, date, read_time
                 FROM blog
                 WHERE deleted = 0 AND id != ?
                 ORDER BY RAND()
                 LIMIT 2",
            );
            $stmt->execute([$id]);

            foreach ($stmt as $r) {
                $related[] = [
                    "id" => $r["id"],
                    "title" => $r["title"],
                    "excerpt" => $r["excerpt"],
                    "date" => $r["date"],
                    "readTime" => $r["read_time"],
                ];
            }
        }

        return jsonResponse($response, ["data" => $related]);
    });

    $app->get("/blogs/{id}/images/{name}", function (
        Request $request,
        Response $response,
        array $args,
    ) {
        $id = basename($args["id"]);
        $name = basename($args["name"]);
        if (!validateId($id) || !validateId($name, '/^[a-zA-Z0-9_@\.\-]+$/')) {
            return jsonResponse($response, ["error" => "Image not found"], 404);
        }
        $file = BLOGS_DIR . "/" . $id . "/" . $name;

        if (!is_file($file)) {
            return jsonResponse($response, ["error" => "Image not found"], 404);
        }

        $ext = strtolower(pathinfo($file, PATHINFO_EXTENSION));
        $mimeTypes = [
            "jpg" => "image/jpeg",
            "jpeg" => "image/jpeg",
            "png" => "image/png",
            "gif" => "image/gif",
            "svg" => "image/svg+xml",
            "webp" => "image/webp",
        ];
        $mime = $mimeTypes[$ext] ?? null;
        if ($mime === null) {
            return jsonResponse($response, ["error" => "Image not found"], 404);
        }

        $response->getBody()->write(file_get_contents($file));
        return $response->withHeader("Content-Type", $mime);
    });

    // Legacy shared-folder image URLs (cached content / old banners)
    $app->get("/blogs/images/{name}", function (
        Request $request,
        Response $response,
        array $args,
    ) {
        return jsonResponse($response, ["error" => "Image not found"], 410);
    });

    $app->get("/blogs/{id}/stats", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }
        $id = basename($args["id"]);
        $ip = clientIp($request);

        $stmt = $pdo->prepare("SELECT views, likes FROM blog WHERE id = ?");
        $stmt->execute([$id]);
        $row = $stmt->fetch();

        $liked = false;
        if ($row) {
            $check = $pdo->prepare(
                "SELECT 1 FROM blog_likes WHERE blog_id = ? AND ip = ?",
            );
            $check->execute([$id, $ip]);
            $liked = (bool) $check->fetchColumn();
        }

        return jsonResponse(
            $response,
            ($row ?: ["views" => 0, "likes" => 0]) + ["liked" => $liked],
        );
    });

    $app->post("/blogs/{id}/view", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }
        $id = basename($args["id"]);
        $ip = clientIp($request);

        if (!validateId($id)) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }
        if (isActionRateLimited($ip, "blog_view")) {
            return jsonResponse(
                $response,
                ["error" => "Too many requests"],
                429,
            );
        }
        incrementActionRateLimit($ip, "blog_view");
        if (!blogExists($pdo, $id)) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }

        $windowStart = floor((int) date("G") / 8) * 8;
        $hour = date("Y-m-d {$windowStart}:00:00");

        $seen = $pdo->prepare(
            "SELECT 1 FROM blog_views WHERE blog_id = ? AND ip = ? AND view_hour = ?",
        );
        $seen->execute([$id, $ip, $hour]);
        $alreadyViewed = (bool) $seen->fetchColumn();

        if (!$alreadyViewed) {
            $pdo->prepare("INSERT IGNORE INTO blog (id) VALUES (?)")->execute([
                $id,
            ]);
            $pdo->prepare(
                "INSERT IGNORE INTO blog_views (blog_id, ip, view_hour) VALUES (?, ?, ?)",
            )->execute([$id, $ip, $hour]);

            $cnt = $pdo->prepare(
                "SELECT COUNT(*) FROM blog_views WHERE blog_id = ?",
            );
            $cnt->execute([$id]);
            $pdo->prepare("UPDATE blog SET views = ? WHERE id = ?")->execute([
                (int) $cnt->fetchColumn(),
                $id,
            ]);
        }

        $stmt = $pdo->prepare("SELECT views FROM blog WHERE id = ?");
        $stmt->execute([$id]);
        return jsonResponse($response, $stmt->fetch());
    });

    $app->post("/blogs/{id}/like", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }
        $id = basename($args["id"]);
        $ip = clientIp($request);

        if (!validateId($id)) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }
        if (isActionRateLimited($ip, "blog_like")) {
            return jsonResponse(
                $response,
                ["error" => "Too many requests"],
                429,
            );
        }
        incrementActionRateLimit($ip, "blog_like");
        if (!blogExists($pdo, $id)) {
            return jsonResponse($response, ["error" => "Blog not found"], 404);
        }

        try {
            $pdo->beginTransaction();

            $pdo->prepare("INSERT IGNORE INTO blog (id) VALUES (?)")->execute([
                $id,
            ]);

            $check = $pdo->prepare(
                "SELECT 1 FROM blog_likes WHERE blog_id = ? AND ip = ?",
            );
            $check->execute([$id, $ip]);
            $liked = (bool) $check->fetchColumn();

            if ($liked) {
                $pdo->prepare(
                    "DELETE FROM blog_likes WHERE blog_id = ? AND ip = ?",
                )->execute([$id, $ip]);
                $liked = false;
            } else {
                $pdo->prepare(
                    "INSERT INTO blog_likes (blog_id, ip) VALUES (?, ?)",
                )->execute([$id, $ip]);
                $liked = true;
            }

            $cnt = $pdo->prepare(
                "SELECT COUNT(*) FROM blog_likes WHERE blog_id = ?",
            );
            $cnt->execute([$id]);
            $pdo->prepare("UPDATE blog SET likes = ? WHERE id = ?")->execute([
                (int) $cnt->fetchColumn(),
                $id,
            ]);

            $pdo->commit();
        } catch (PDOException $e) {
            if ($pdo->inTransaction()) {
                $pdo->rollBack();
            }
            error_log("Like toggle failed: " . $e->getMessage());
            return jsonResponse($response, ["error" => "Database error"], 500);
        }

        $stmt = $pdo->prepare("SELECT likes FROM blog WHERE id = ?");
        $stmt->execute([$id]);
        $likes = (int) $stmt->fetchColumn();

        return jsonResponse($response, ["likes" => $likes, "liked" => $liked]);
    });
};
