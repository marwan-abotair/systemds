/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

package org.apache.sysds.test.functions.io.parquet;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.apache.hadoop.fs.Path;
import org.apache.parquet.example.data.Group;
import org.apache.parquet.example.data.simple.SimpleGroupFactory;
import org.apache.parquet.hadoop.ParquetWriter;
import org.apache.parquet.hadoop.example.ExampleParquetWriter;
import org.apache.parquet.schema.MessageType;
import org.apache.parquet.schema.MessageTypeParser;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SaveMode;
import org.apache.spark.sql.SparkSession;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.io.FrameReaderParquet;
import org.apache.sysds.runtime.io.FrameReaderParquetParallel;
import org.apache.sysds.runtime.io.FrameWriterParquet;
import org.apache.sysds.test.functions.io.parquet.ParquetTestUtils.ParquetMetadataInfo;
import org.apache.sysds.test.TestUtils;
import org.junit.AfterClass;
import org.junit.Assert;
import org.junit.BeforeClass;
import org.junit.Test;

/**
 * Verifies the parquet frame readers against Spark's parquet reader on Spark-written files.
 */
public class ReadParquetTest {

	// Generated once per test class with Spark's DataFrameWriter
	private static File testFileDir;
	private static String[] FILENAMES;
	private static String nullableFile;

	@BeforeClass
	public static void generateTestFiles() throws Exception {
		testFileDir = Files.createTempDirectory("systemds_parquet_public_test_files").toFile();
		Map<String, String> files = ParquetTestUtils.generatePublicTestFiles(testFileDir);
		FILENAMES = new String[] {files.get("userdata1"), files.get("alltypes_plain"), files.get("all")};
		nullableFile = new File(testFileDir, "nullable.parquet").getPath();
		ParquetTestUtils.sparkSession().sql("SELECT * FROM VALUES (0, false), "
			+ "(CAST(NULL AS INT), CAST(NULL AS BOOLEAN)), (7, true) AS data(number, flag)")
			.coalesce(1).write().parquet(nullableFile);
	}

	@AfterClass
	public static void cleanupTestFiles() {
		deleteRecursive(testFileDir);
	}

	private static void deleteRecursive(File f) {
		File[] children = f.listFiles();
		if(children != null)
			for(File c : children)
				deleteRecursive(c);
		f.delete();
	}

	@Test
	public void testReadMatchesSpark() throws Exception {
		for(String filename : FILENAMES) {
			ParquetMetadataInfo info = ParquetTestUtils.inferMetadata(filename);

			// Compare Spark rows directly because ordinary primitive frame columns turn nulls into defaults.
			List<Row> expected = ParquetTestUtils.sparkSession().read().parquet(filename).collectAsList();
			FrameBlock actual = new FrameReaderParquet().readFrameFromHDFS(filename, info.schema, info.names, info.rlen,
				info.clen);

			Assert.assertEquals(expected.size(), actual.getNumRows());
			Assert.assertEquals(info.clen, actual.getNumColumns());
			for(int c = 0; c < info.clen; c++) {
				boolean hasNull = false;
				for(int r = 0; r < expected.size(); r++) {
					Object value = expected.get(r).get(c);
					hasNull |= value == null;
					Assert.assertEquals(info.names[c] + " row " + r, value, actual.get(r, c));
				}
				Assert.assertEquals(hasNull, actual.getColumn(c).containsNull());
			}
		}
	}

	@Test
	public void testReadUsesFooterColumnNames() throws IOException {
		ValueType[] schema = {ValueType.INT64, ValueType.STRING, ValueType.FP64};
		String[] names = {"id", "first_name", "salary"};
		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			FrameBlock actual = reader.readFrameFromHDFS(FILENAMES[0], schema, 5, 3);

			Assert.assertArrayEquals(names, actual.getColumnNames());
			Assert.assertArrayEquals(schema, actual.getSchema());
			Assert.assertEquals(5, actual.getNumRows());
			Assert.assertEquals(1L, actual.get(0, 0));
			Assert.assertEquals("Amanda", actual.get(0, 1));
			Assert.assertEquals(49756.53, actual.get(0, 2));
			Assert.assertNull(actual.get(3, 2));

			FrameBlock defaultSchema = reader.readFrameFromHDFS(FILENAMES[0], 5, 2);
			Assert.assertArrayEquals(new String[] {"id", "first_name"}, defaultSchema.getColumnNames());
			Assert.assertEquals("1", defaultSchema.get(0, 0));
			Assert.assertEquals("Amanda", defaultSchema.get(0, 1));
		}
	}

	@Test
	public void testReorderedDefaultColumnNames() throws IOException {
		String file = new File(testFileDir, "reordered_defaults").getPath();
		ParquetTestUtils.sparkSession().sql("SELECT 20 AS C2, 10 AS C1").coalesce(1).write().parquet(file);

		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			FrameBlock first = reader.readFrameFromHDFS(file, new ValueType[] {ValueType.INT64}, 1, 1);
			Assert.assertArrayEquals(new String[] {"C1"}, first.getColumnNames());
			Assert.assertEquals(10L, first.get(0, 0));

			FrameBlock both = reader.readFrameFromHDFS(file, 1, 2);
			Assert.assertArrayEquals(new String[] {"C1", "C2"}, both.getColumnNames());
			Assert.assertEquals("10", both.get(0, 0));
			Assert.assertEquals("20", both.get(0, 1));
		}
	}

	@Test
	public void testMixedPartSchemas() throws IOException {
		File dir = new File(testFileDir, "mixed_parts");
		ParquetTestUtils.sparkSession().sql("SELECT 10 AS id, true AS flag").coalesce(1).write().parquet(dir.getPath());
		File second = new File(dir, "part-z.parquet");
		FrameBlock part = new FrameBlock(new ValueType[] {ValueType.INT32, ValueType.INT32},
			new String[] {"flag", "id"}, new String[][] {{"1", "20"}});
		new FrameWriterParquet().writeFrameToHDFS(part, second.getPath(), 1, 2);

		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			// The requested id is required in the first part and optional in the second.
			FrameBlock ids = reader.readFrameFromHDFS(dir.getPath(), new ValueType[] {ValueType.INT64},
				new String[] {"id"}, 2, 1);
			Assert.assertEquals(10L, ids.get(0, 0));
			Assert.assertEquals(20L, ids.get(1, 0));

			IOException error = Assert.assertThrows(IOException.class, () -> reader.readFrameFromHDFS(dir.getPath(),
				new ValueType[] {ValueType.BOOLEAN}, new String[] {"flag"}, 2, 1));
			Assert.assertTrue(error.getMessage(), error.getMessage().contains(second.getName()));
			Assert.assertTrue(error.getMessage(), error.getMessage().contains("flag"));
		}
	}

	@Test
	public void testMultipartSignedIntegerAnnotations() throws IOException {
		File dir = Files.createDirectory(new File(testFileDir, "signed_integer_parts").toPath()).toFile();
		String[] fields = {
			"required int32 i32; required int64 i64 (INT_64); required int32 narrow;",
			"required int32 i32 (INT_32); required int64 i64; required int32 narrow (INT_16);"
		};
		long value = 1L << 40;
		for(int i = 0; i < fields.length; i++) {
			MessageType schema = MessageTypeParser.parseMessageType("message signed_integers {" + fields[i] + "}");
			SimpleGroupFactory groups = new SimpleGroupFactory(schema);
			try(ParquetWriter<Group> writer = ExampleParquetWriter.builder(new Path(dir.getPath(), "part-" + i + ".parquet"))
				.withConf(ConfigurationManager.getCachedJobConf()).withType(schema).build()) {
				writer.write(groups.newGroup().append("i32", -10 - i).append("i64", value + i).append("narrow", 7));
			}
		}

		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			FrameBlock result = reader.readFrameFromHDFS(dir.getPath(), new ValueType[] {ValueType.INT32, ValueType.INT64},
				new String[] {"i32", "i64"}, 2, 2);
			for(int i = 0; i < fields.length; i++) {
				Assert.assertEquals(-10 - i, result.get(i, 0));
				Assert.assertEquals(value + i, result.get(i, 1));
			}
			IOException error = Assert.assertThrows(IOException.class, () -> reader.readFrameFromHDFS(dir.getPath(),
				new ValueType[] {ValueType.INT32}, new String[] {"narrow"}, 2, 1));
			Assert.assertTrue(error.getMessage(), error.getMessage().contains("Incompatible Parquet column narrow"));
		}
	}

	@Test
	public void testReadNullablePrimitiveValues() throws IOException {
		ValueType[] schema = {ValueType.INT32, ValueType.BOOLEAN};
		String[] names = {"number", "flag"};
		FrameBlock actual = new FrameReaderParquet().readFrameFromHDFS(nullableFile, schema, names, 3, 2);

		Assert.assertEquals(0, actual.get(0, 0));
		Assert.assertEquals(false, actual.get(0, 1));
		Assert.assertEquals(7, actual.get(2, 0));
		Assert.assertEquals(true, actual.get(2, 1));
		Assert.assertEquals("Missing integer and boolean", Arrays.asList(null, null),
			Arrays.asList(actual.get(1, 0), actual.get(1, 1)));
	}

	@Test
	public void testReadNullableConvertedValues() throws IOException {
		ValueType[] schema = {ValueType.INT64};
		String[] names = {"number"};
		FrameBlock actual = new FrameReaderParquet().readFrameFromHDFS(nullableFile, schema, names, 3, 1);

		Assert.assertEquals(0L, actual.get(0, 0));
		Assert.assertEquals(7L, actual.get(2, 0));
		Assert.assertNull("Missing integer converted to INT64", actual.get(1, 0));
	}

	@Test
	public void testParallelReadNullableParts() throws IOException {
		// Rows 49 and 50 belong to different files but share a packed presence word.
		File dir = new File(testFileDir, "nullable_parts");
		ParquetTestUtils.sparkSession().range(0, 100, 1, 2)
			.selectExpr("if(id in (49, 50), null, cast(id as int)) as number",
				"if(id in (49, 50), null, id % 2 = 1) as flag")
			.write().mode(SaveMode.Overwrite).parquet(dir.getPath());
		Assert.assertEquals(2, dir.listFiles((d, name) -> name.startsWith("part-")).length);

		ValueType[] schema = {ValueType.INT64, ValueType.BOOLEAN};
		String[] names = {"number", "flag"};
		FrameBlock actual = new FrameReaderParquetParallel().readFrameFromHDFS(dir.getPath(), schema, names, 100, 2);
		for(int r = 0; r < 100; r++) {
			boolean missing = r == 49 || r == 50;
			Assert.assertEquals(missing ? null : (long) r, actual.get(r, 0));
			Assert.assertEquals(missing ? null : r % 2 == 1, actual.get(r, 1));
		}
	}

	@Test
	public void testColumnSubsetProjection() throws Exception {
		// request a reordered subset of columns (d, a, c; skip b)
		File temp = Files.createTempFile("systemds_subset_parquet", ".parquet").toFile();
		try {
			ValueType[] fullSchema = {ValueType.INT64, ValueType.STRING, ValueType.FP64, ValueType.BOOLEAN};
			String[] fullNames = {"a", "b", "c", "d"};
			FrameBlock original = new FrameBlock(fullSchema, fullNames,
				new String[][] {{"10", "x", "1.5", "true"}, {"20", "y", "2.5", "false"}, {"30", "z", "3.5", "true"}});
			new FrameWriterParquet().writeFrameToHDFS(original, temp.getPath(), 3, 4);

			ValueType[] subSchema = {ValueType.BOOLEAN, ValueType.INT64, ValueType.FP64};
			String[] subNames = {"d", "a", "c"};

			FrameBlock expected = ParquetTestUtils.sparkReadAsFrame(temp.getPath(), subSchema, subNames);
			FrameBlock actual = new FrameReaderParquet().readFrameFromHDFS(temp.getPath(), subSchema, subNames, 3, 3);

			TestUtils.compareFrames(expected, actual, false);
		}
		finally {
			temp.delete();
		}
	}

	@Test
	public void testLogicalTypeProjection() throws IOException {
		String file = new File(testFileDir, "logical_types").getPath();
		ParquetTestUtils.sparkSession().sql("SELECT CAST(-7 AS SMALLINT) AS small_number, "
			+ "CAST(12.34 AS DECIMAL(7,2)) AS amount, CAST('text' AS BINARY) AS legacy_text")
			.coalesce(1).write().mode(SaveMode.Overwrite).parquet(file);

		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			FrameBlock result = reader.readFrameFromHDFS(file, new ValueType[] {ValueType.INT32, ValueType.STRING},
				new String[] {"small_number", "legacy_text"}, 1, 2);
			Assert.assertEquals(-7, result.get(0, 0));
			Assert.assertEquals("text", result.get(0, 1));

			// Spark stores this decimal as an unscaled INT32. Neither decoding path may expose it as 1234.
			for(ValueType type : new ValueType[] {ValueType.INT32, ValueType.FP64}) {
				IOException error = Assert.assertThrows(IOException.class, () -> reader.readFrameFromHDFS(file,
					new ValueType[] {type}, new String[] {"amount"}, 1, 1));
				Assert.assertTrue(error.getMessage(), error.getMessage().contains("DECIMAL"));
				Assert.assertTrue(error.getMessage(), error.getMessage().contains("amount"));
			}
		}
	}

	@Test
	public void testRawTemporalColumns() throws IOException {
		File dir = Files.createDirectory(new File(testFileDir, "temporal").toPath()).toFile();
		MessageType parquetSchema = MessageTypeParser.parseMessageType("message temporal {"
			+ " optional int32 day (DATE); optional int32 millis (TIME(MILLIS,true));"
			+ " optional int64 micros (TIME(MICROS,false)); optional int64 stamp (TIMESTAMP(MICROS,true)); }");
		SimpleGroupFactory groups = new SimpleGroupFactory(parquetSchema);
		long stamp = 9_007_199_254_740_993L;
		try(ParquetWriter<Group> writer = ExampleParquetWriter.builder(new Path(dir.getPath(), "part-0.parquet"))
			.withConf(ConfigurationManager.getCachedJobConf()).withType(parquetSchema).build()) {
			writer.write(groups.newGroup().append("day", -1).append("millis", 1234)
				.append("micros", 1_234_567L).append("stamp", stamp));
		}
		try(ParquetWriter<Group> writer = ExampleParquetWriter.builder(new Path(dir.getPath(), "part-1.parquet"))
			.withConf(ConfigurationManager.getCachedJobConf()).withType(parquetSchema).build()) {
			writer.write(groups.newGroup());
		}

		String[] names = {"stamp", "day", "micros", "millis"};
		ValueType[] types = {ValueType.INT64, ValueType.INT32, ValueType.INT64, ValueType.INT32};
		Object[] expected = {stamp, -1, 1_234_567L, 1234};
		FrameReaderParquet[] readers = {new FrameReaderParquet(), new FrameReaderParquetParallel()};
		for(FrameReaderParquet reader : readers) {
			FrameBlock result = reader.readFrameFromHDFS(dir.getPath(), types, names, 2, 4);
			for(int c = 0; c < names.length; c++) {
				Assert.assertEquals(names[c], expected[c], result.get(0, c));
				Assert.assertNull(names[c], result.get(1, c));

				String name = names[c];
				ValueType wrong = types[c] == ValueType.INT32 ? ValueType.INT64 : ValueType.INT32;
				IOException error = Assert.assertThrows(IOException.class, () -> reader.readFrameFromHDFS(dir.getPath(),
					new ValueType[] {wrong}, new String[] {name}, 2, 1));
				Assert.assertTrue(error.getMessage(),
					error.getMessage().contains("Unsupported Parquet logical type")
						&& error.getMessage().contains("for column: " + name));
			}
			IOException error = Assert.assertThrows(IOException.class, () -> reader.readFrameFromHDFS(dir.getPath(), 2, 1));
			Assert.assertTrue(error.getMessage(), error.getMessage().contains("for column: day"));
		}
	}

	@Test
	public void testInt96ColumnRejectedOthersReadable() throws Exception {
		String file = ParquetTestUtils.writeInt96TimestampFile(testFileDir);

		ValueType[] fullSchema = {ValueType.INT32, ValueType.INT64, ValueType.STRING};
		String[] fullNames = {"id", "ts", "name"};
		try {
			new FrameReaderParquet().readFrameFromHDFS(file, fullSchema, fullNames, 3, 3);
			Assert.fail("Expected rejection of the INT96 column");
		}
		catch(IOException e) {
			Assert.assertTrue(e.getMessage(), e.getMessage().contains("INT96"));
		}

		ValueType[] subSchema = {ValueType.INT32, ValueType.STRING};
		String[] subNames = {"id", "name"};
		FrameBlock expected = ParquetTestUtils.sparkReadAsFrame(file, subSchema, subNames);
		FrameBlock actual = new FrameReaderParquet().readFrameFromHDFS(file, subSchema, subNames, 3, 2);
		TestUtils.compareFrames(expected, actual, false);
	}

	@Test
	public void testEmptyFile() throws Exception {
		File temp = Files.createTempFile("systemds_empty_parquet", ".parquet").toFile();
		try {
			ValueType[] schema = {ValueType.INT64, ValueType.STRING};
			String[] names = {"a", "b"};
			FrameBlock empty = new FrameBlock(schema, names, new String[0][]);
			new FrameWriterParquet().writeFrameToHDFS(empty, temp.getPath(), 0, 2);

			FrameBlock result = new FrameReaderParquet().readFrameFromHDFS(temp.getPath(), schema, names, 0, 2);

			Assert.assertEquals("Empty file should yield 0 rows", 0, result.getNumRows());
			Assert.assertEquals(2, result.getNumColumns());
		}
		finally {
			temp.delete();
		}
	}

	@Test
	public void testReadSparkOutputDirectory() throws Exception {
		// raw Spark output layout: a directory with _SUCCESS marker, .crc files and uuid part names;
		// repartition shuffles rows across the part files, so values are verified keyed by id
		File dir = new File(testFileDir, "spark_dir_out");
		ValueType[] schema = {ValueType.INT64, ValueType.FP64, ValueType.STRING};
		String[] names = {"id", "val", "name"};
		SparkSession spark = ParquetTestUtils.sparkSession();
		spark.range(100).selectExpr("id", "id * 0.5d as val", "concat('r', id) as name").repartition(2).write()
			.mode(SaveMode.Overwrite).parquet(dir.getPath());
		Assert.assertTrue(new File(dir, "_SUCCESS").exists());

		FrameBlock serial = new FrameReaderParquet().readFrameFromHDFS(dir.getPath(), schema, 100, 3);
		Assert.assertArrayEquals(names, serial.getColumnNames());
		Assert.assertEquals(100, serial.getNumRows());
		boolean[] seen = new boolean[100];
		for(int r = 0; r < 100; r++) {
			int id = ((Long) serial.get(r, 0)).intValue();
			Assert.assertFalse("duplicate id " + id, seen[id]);
			seen[id] = true;
			Assert.assertEquals(id * 0.5, (Double) serial.get(r, 1), 0);
			Assert.assertEquals("r" + id, serial.get(r, 2));
		}

		FrameBlock parallel = new FrameReaderParquetParallel().readFrameFromHDFS(dir.getPath(), schema, 100, 3);
		Assert.assertArrayEquals(names, parallel.getColumnNames());
		TestUtils.compareFrames(serial, parallel, false);
	}

	@Test
	public void testParallelReaderMatchesSequential() throws Exception {
		for(String filename : FILENAMES) {
			ParquetMetadataInfo info = ParquetTestUtils.inferMetadata(filename);

			FrameReaderParquet sequential = new FrameReaderParquet();
			FrameBlock expected = sequential.readFrameFromHDFS(filename, info.schema, info.names, info.rlen, info.clen);

			FrameReaderParquetParallel parallel = new FrameReaderParquetParallel();
			FrameBlock actual = parallel.readFrameFromHDFS(filename, info.schema, info.names, info.rlen, info.clen);

			TestUtils.compareFrames(expected, actual, false);
		}
	}
}
