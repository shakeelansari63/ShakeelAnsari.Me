<?php

use Psr\Http\Message\ResponseInterface as Response;
use Psr\Http\Message\ServerRequestInterface as Request;
use Slim\App;

return function (App $app, ?PDO $pdo) {
    $app->get("/learn/subjects", function (
        Request $request,
        Response $response,
    ) use ($pdo) {
        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }

        try {
            $stmt = $pdo->query(
                "SELECT id, title, folder, sort_order, thumbnail
                 FROM learn_subjects
                 ORDER BY sort_order DESC, id ASC",
            );
            $subjects = $stmt->fetchAll();
            return jsonResponse($response, ["data" => $subjects]);
        } catch (PDOException $e) {
            return jsonResponse($response, ["error" => "Database error"], 500);
        }
    });

    $app->get("/learn/subjects/{id}/chapters", function (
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

        $subjectId = basename($args["id"]);
        if (!validateId($subjectId)) {
            return jsonResponse($response, ["error" => "Invalid subject ID"], 400);
        }

        try {
            $stmt = $pdo->prepare(
                "SELECT id, chapter_id, title, sort_order
                 FROM learn_chapters
                 WHERE subject_id = ?
                 ORDER BY sort_order ASC, id ASC",
            );
            $stmt->execute([$subjectId]);
            $chapters = $stmt->fetchAll();
            return jsonResponse($response, ["data" => $chapters]);
        } catch (PDOException $e) {
            return jsonResponse($response, ["error" => "Database error"], 500);
        }
    });

    $app->get("/learn/subjects/{subjectId}/chapters/{chapterId}/content", function (
        Request $request,
        Response $response,
        array $args,
    ) use ($pdo) {
        $subjectId = basename($args["subjectId"]);
        $chapterId = basename($args["chapterId"]);

        if (!validateId($subjectId) || !validateId($chapterId)) {
            return jsonResponse($response, ["error" => "Invalid ID format"], 400);
        }

        if (!$pdo) {
            return jsonResponse(
                $response,
                ["error" => "Database not available"],
                503,
            );
        }

        try {
            $stmt = $pdo->prepare(
                "SELECT c.id, c.md_file, c.title, c.sort_order, s.folder
                 FROM learn_chapters c
                 JOIN learn_subjects s ON s.id = c.subject_id
                 WHERE c.subject_id = ? AND c.chapter_id = ?",
            );
            $stmt->execute([$subjectId, $chapterId]);
            $row = $stmt->fetch();

            if (!$row) {
                return jsonResponse(
                    $response,
                    ["error" => "Chapter not found"],
                    404,
                );
            }

            $folder = safePathSegment((string) ($row["folder"] ?? ""));
            $mdFile = safePathSegment((string) ($row["md_file"] ?? ""));
            if ($folder === null || $mdFile === null) {
                return jsonResponse(
                    $response,
                    ["error" => "Chapter file not found"],
                    404,
                );
            }

            $file = LEARN_DIR . "/" . $folder . "/" . $mdFile;

            if (!file_exists($file)) {
                return jsonResponse(
                    $response,
                    ["error" => "Chapter file not found"],
                    404,
                );
            }

            // Neighbours in the same subject, using the same ordering as the
            // chapter list (sort_order, then id for ties). Titles are included
            // so the reader can render its prev/next bar without a second call.
            $neighbourSql =
                "SELECT chapter_id, title
                 FROM learn_chapters
                 WHERE subject_id = ? AND (sort_order %s ? OR (sort_order = ? AND id %s ?))
                 ORDER BY sort_order %s, id %s
                 LIMIT 1";

            $prevStmt = $pdo->prepare(sprintf($neighbourSql, "<", "<", "DESC", "DESC"));
            $prevStmt->execute([
                $subjectId,
                (int) $row["sort_order"],
                (int) $row["sort_order"],
                (int) $row["id"],
            ]);
            $prev = $prevStmt->fetch() ?: null;

            $nextStmt = $pdo->prepare(sprintf($neighbourSql, ">", ">", "ASC", "ASC"));
            $nextStmt->execute([
                $subjectId,
                (int) $row["sort_order"],
                (int) $row["sort_order"],
                (int) $row["id"],
            ]);
            $next = $nextStmt->fetch() ?: null;

            $rawContent = file_get_contents($file);
            $content = rewriteLearnImageUrls($rawContent, $folder);

            $seo = seoDefaults();
            $canonical =
                $seo["domain"] .
                "/learn/" .
                rawurlencode($subjectId) .
                "/" .
                rawurlencode($chapterId);
            $meta = parseFrontmatter($rawContent);
            $jsonLd = jsonLdLearningResource($seo, [
                "title" => $row["title"],
                "excerpt" => markdownExcerpt(
                    $meta["content"] ?? $rawContent,
                ),
                "canonical" => $canonical,
            ]);

            return jsonResponse($response, [
                "title" => $row["title"],
                "content" => $content,
                "prev" => $prev,
                "next" => $next,
                "jsonLd" => $jsonLd,
            ]);
        } catch (PDOException $e) {
            return jsonResponse($response, ["error" => "Database error"], 500);
        }
    });

    $app->get("/learn/images/{folder}/{name}", function (
        Request $request,
        Response $response,
        array $args,
    ) {
        $folder = basename($args["folder"]);
        $name = basename($args["name"]);

        $mimeTypes = [
            "jpg" => "image/jpeg",
            "jpeg" => "image/jpeg",
            "png" => "image/png",
            "gif" => "image/gif",
            "svg" => "image/svg+xml",
            "webp" => "image/webp",
            "bmp" => "image/bmp",
        ];

        $ext = strtolower(pathinfo($name, PATHINFO_EXTENSION));

        // Only serve known image types with safe filenames (no dotfiles/traversal).
        if (
            !validateId($folder, '/^[a-zA-Z0-9_-]+$/') ||
            !validateId($name, '/^[a-zA-Z0-9_\.-]+$/') ||
            str_contains($name, "..") ||
            str_starts_with($name, ".") ||
            !isset($mimeTypes[$ext])
        ) {
            $response->getBody()->write("");
            return $response->withStatus(400);
        }

        // Resolve symlinks and require the file to stay inside this subject's images/.
        $imagesDir = realpath(LEARN_DIR . "/" . $folder . "/images");
        $file = false;
        if ($imagesDir !== false) {
            $candidate = realpath($imagesDir . "/" . $name);
            if (
                $candidate !== false &&
                is_file($candidate) &&
                str_starts_with($candidate, $imagesDir . DIRECTORY_SEPARATOR)
            ) {
                $file = $candidate;
            }
        }

        if ($file === false) {
            $file = LEARN_DIR . "/_default_thumbnail.svg";
            $ext = "svg";
        }

        $response->getBody()->write(file_get_contents($file));
        return $response->withHeader("Content-Type", $mimeTypes[$ext]);
    });
};
