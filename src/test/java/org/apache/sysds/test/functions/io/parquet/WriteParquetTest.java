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

import org.apache.hadoop.fs.Path;
import org.apache.parquet.column.EncodingStats;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.util.HadoopInputFile;
import org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.parquet.hadoop.metadata.CompressionCodecName;
import org.apache.parquet.schema.LogicalTypeAnnotation;
import org.apache.parquet.schema.PrimitiveType;
import org.apache.parquet.schema.PrimitiveType.PrimitiveTypeName;
import org.apache.parquet.schema.Type;
import org.apache.parquet.schema.Types;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.types.DataTypes;
import org.apache.sysds.common.Types.ValueType;
import org.apache.sysds.conf.ConfigurationManager;
import org.apache.sysds.hops.OptimizerUtils;
import org.apache.sysds.runtime.frame.data.FrameBlock;
import org.apache.sysds.runtime.frame.data.columns.Array;
import org.apache.sysds.runtime.frame.data.columns.ArrayFactory;
import org.apache.sysds.runtime.io.FrameReaderParquet;
import org.apache.sysds.runtime.io.FrameReaderParquetParallel;
import org.apache.sysds.runtime.io.FrameWriterParquet;
import org.apache.sysds.runtime.io.FrameWriterParquet.DictEncoding;
import org.apache.sysds.runtime.io.FrameWriterParquetParallel;
import org.apache.sysds.test.TestUtils;
import org.apache.sysds.test.functions.io.parquet.ParquetTestUtils.ParquetMetadataInfo;
import org.apache.sysds.utils.stats.InfrastructureAnalyzer;
import org.junit.After;
import org.junit.AfterClass;
import org.junit.Assert;
import org.junit.BeforeClass;
import org.junit.Test;
import org.mockito.MockedStatic;
import org.mockito.Mockito;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Verifies the parquet frame writers against Spark's parquet reader.
 * Column 0 carries the row index so Spark reads of multi-file outputs can be compared order-independently (sorted by
 * id), since engines do not guarantee row order across files.
 */
public class WriteParquetTest {

	private static final String TEMP_FILE = System.getProperty("java.io.tmpdir")
		+ "/systemds_write_parquet_test.parquet";
	private static final String TEMP_PAR_PATH = System.getProperty("java.io.tmpdir")
		+ "/systemds_write_parquet_test_par";

	private static final ValueType[] SCHEMA = {ValueType.INT64, ValueType.STRING, ValueType.FP64, ValueType.BOOLEAN,
		ValueType.INT32, ValueType.FP32};
	private static final long SEED = 4669201;

	// See ParquetTestUtils.generatePublicTestFiles(): these are generated with Spark's DataFrameWriter
	private static File testFileDir;
	private static String[] PUBLIC_FILES;

	@BeforeClass
	public static void generateTestFiles() throws Exception {
		testFileDir = Files.createTempDirectory("systemds_parquet_public_test_files").toFile();
		Map<String, String> files = ParquetTestUtils.generatePublicTestFiles(testFileDir);
		PUBLIC_FILES = new String[] {files.get("userdata1"), files.get("alltypes_plain"), files.get("all")};
	}

	@AfterClass
	public static void cleanupTestFiles() {
		File[] children = testFileDir.listFiles();
		if(children != null)
			for(File f : children)
				f.delete();
		testFileDir.delete();
	}

	@After
	public void cleanup() {
		new File(TEMP_FILE).delete();
		deleteRecursive(new File(TEMP_PAR_PATH));
	}

	private static void deleteRecursive(File f) {
		if(f.isDirectory())
			for(File c : f.listFiles())
				deleteRecursive(c);
		f.delete();
	}

	@Test
	public void testSparkReadsNullableColumns() throws Exception {
		String[] names = {"id", "age", "active"};

		Array<?>[] columns = {
				ArrayFactory.create(new long[] {1, 2, 3, 4}),
				ArrayFactory.create(new Integer[] {25, null, 0, 42}),
				ArrayFactory.create(new Boolean[] {true, null, false, true})
		};

		FrameBlock original = new FrameBlock(columns, names);

		// make sure the frame still contains nulls before writing
		Assert.assertNull(original.get(1, 1));
		Assert.assertNull(original.get(1, 2));

		FrameWriterParquet writer = new FrameWriterParquet();
		writer.writeFrameToHDFS(original, TEMP_FILE,
				original.getNumRows(), original.getNumColumns());

		Dataset<Row> result = ParquetTestUtils.sparkSession()
				.read().parquet(TEMP_FILE).orderBy("id");

		Assert.assertArrayEquals(names, result.columns());
		Assert.assertEquals(DataTypes.LongType, result.schema().apply("id").dataType());
		Assert.assertEquals(DataTypes.IntegerType, result.schema().apply("age").dataType());
		Assert.assertEquals(DataTypes.BooleanType, result.schema().apply("active").dataType());

		List<Row> rows = result.collectAsList();
		Assert.assertEquals(4, rows.size());

		for(int i = 0; i < rows.size(); i++) {
			Assert.assertEquals(original.get(i, 0), rows.get(i).get(0));
			Assert.assertEquals(original.get(i, 1), rows.get(i).get(1));
			Assert.assertEquals(original.get(i, 2), rows.get(i).get(2));
		}
	}

	@Test
	public void testSparkReadsUtf8Strings() throws Exception {
		String[] names = {"id", "text"};
		String[] values = {"Berlin", "Grüße", "مرحبا", "東京", "", null};

		Array<?>[] columns = {
				ArrayFactory.create(new long[] {1, 2, 3, 4, 5, 6}),
				ArrayFactory.create(values)
		};

		FrameBlock original = new FrameBlock(columns, names);

		FrameWriterParquet writer = new FrameWriterParquet();
		writer.writeFrameToHDFS(original, TEMP_FILE,
				original.getNumRows(), original.getNumColumns());

		Path path = new Path(TEMP_FILE);

		try(ParquetFileReader reader = ParquetFileReader.open(
				HadoopInputFile.fromPath(path, ConfigurationManager.getCachedJobConf()))) {

			// strings are stored as BINARY with a STRING annotation
			PrimitiveType textColumn = reader.getFooter()
					.getFileMetaData()
					.getSchema()
					.getType("text")
					.asPrimitiveType();

			Assert.assertEquals(PrimitiveType.PrimitiveTypeName.BINARY,
					textColumn.getPrimitiveTypeName());

			Assert.assertEquals(LogicalTypeAnnotation.stringType(),
					textColumn.getLogicalTypeAnnotation());

			Assert.assertEquals(Type.Repetition.OPTIONAL,
					textColumn.getRepetition());
		}

		Dataset<Row> result = ParquetTestUtils.sparkSession()
				.read().parquet(TEMP_FILE).orderBy("id");

		Assert.assertArrayEquals(names, result.columns());
		Assert.assertEquals(DataTypes.StringType,
				result.schema().apply("text").dataType());

		List<Row> rows = result.collectAsList();
		Assert.assertEquals(values.length, rows.size());

		for(int i = 0; i < values.length; i++) {
			Assert.assertEquals(i + 1L, rows.get(i).getLong(0));
			Assert.assertEquals(values[i], rows.get(i).getString(1));
		}
	}

	/**
	 * Tests parallel parquet writes with two output partitions.
	 * The size estimate and write parallelism are mocked to exercise
	 * the partitioning logic with a small frame.
	 */
	@Test
	public void testParallelWriterPreservesMultiPartData() throws Exception {
		String[] names = {"id", "age", "active", "text"};

		Array<?>[] columns = {
				ArrayFactory.create(new long[] {1, 2, 3, 4, 5, 6, 7}),
				ArrayFactory.create(new Integer[] {25, 0, 42, null, 0, 31, null}),
				ArrayFactory.create(new Boolean[] {true, false, true, null, false, true, false}),
				ArrayFactory.create(new String[] {"Berlin", "Grüße", "東京", "مرحبا", "", "München", null})
		};

		FrameBlock original = new FrameBlock(columns, names);

		// check the values on either side of the partition boundary
		Assert.assertNull(original.get(3, 1));
		Assert.assertNull(original.get(3, 2));
		Assert.assertNull(original.get(6, 3));
		Assert.assertEquals(0, original.get(4, 1));
		Assert.assertEquals(false, original.get(4, 2));
		Assert.assertEquals("", original.get(4, 3));

		writeFrameWithParallelism(original, 2);

		List<Type> expectedFields = Arrays.asList(
				Types.optional(PrimitiveTypeName.INT64).named("id"),
				Types.optional(PrimitiveTypeName.INT32).named("age"),
				Types.optional(PrimitiveTypeName.BOOLEAN).named("active"),
				Types.optional(PrimitiveTypeName.BINARY)
						.as(LogicalTypeAnnotation.stringType()).named("text")
		);

		verifyPartFiles(expectedFields, 3, 4);

		// read all parts together without supplying a schema
		Dataset<Row> result = ParquetTestUtils.sparkSession()
				.read().parquet(TEMP_PAR_PATH);

		Assert.assertArrayEquals(names, result.columns());
		Assert.assertEquals(DataTypes.LongType, result.schema().apply("id").dataType());
		Assert.assertEquals(DataTypes.IntegerType, result.schema().apply("age").dataType());
		Assert.assertEquals(DataTypes.BooleanType, result.schema().apply("active").dataType());
		Assert.assertEquals(DataTypes.StringType, result.schema().apply("text").dataType());

		List<Row> rows = result.orderBy("id").collectAsList();
		Assert.assertEquals(original.getNumRows(), rows.size());

		for(int r = 0; r < rows.size(); r++) {
			for(int c = 0; c < names.length; c++) {
				Assert.assertEquals("ID " + original.get(r, 0) + ", column " + names[c],
						original.get(r, c), rows.get(r).get(c));
			}
		}
	}

	@Test
	public void testParallelWriterSkipsEmptyPartitions() throws Exception {
		String[] names = {"id"};
		Array<?>[] columns = {ArrayFactory.create(new long[] {1,2,3,4,5})};

		FrameBlock original = new FrameBlock(columns, names);

		// five rows across four threads result in three non-empty partitions
		writeFrameWithParallelism(original, 4);

		List<Type> expectedFields = Arrays.asList(
				Types.optional(PrimitiveTypeName.INT64).named("id"));

		verifyPartFiles(expectedFields, 1, 2, 2);
	}

	/**
	 * Checks that each configured compression codec is recorded in the
	 * parquet footer and that Spark can read the resulting file.
	 */
	@Test
	public void testSparkReadsCompressedParquet() throws Exception {
		FrameBlock original = indexedRandomFrame(100);

		CompressionCodecName[] codecs = {
				CompressionCodecName.UNCOMPRESSED,
				CompressionCodecName.SNAPPY,
				CompressionCodecName.GZIP,
				CompressionCodecName.ZSTD,
		};

		for(CompressionCodecName codec : codecs) {
			FrameWriterParquet writer = new FrameWriterParquet(
					codec, FrameWriterParquet.DictEncoding.STRING_ONLY
			);

			writer.writeFrameToHDFS(original, TEMP_FILE, original.getNumRows(), original.getNumColumns());

			Path path = new Path(TEMP_FILE);

			// verify the compression codec of each column chunk
			try(ParquetFileReader reader = ParquetFileReader.open(
				HadoopInputFile.fromPath(path, ConfigurationManager.getCachedJobConf()))) {
				Assert.assertFalse(reader.getFooter().getBlocks().isEmpty());

				for (BlockMetaData block : reader.getFooter().getBlocks()) {
					for (ColumnChunkMetaData column : block.getColumns()) {
						Assert.assertEquals(codec, column.getCodec());
					}
				}
			}

			FrameBlock result = sparkReadSorted(TEMP_FILE, original.getColumnNames());
			TestUtils.compareFrames(original, result, false);
		}
	}

	@Test
	public void testSparkReadsDictionaryEncodedParquet() throws Exception {
		String[] names = {"id", "city", "category"};
		String[] values = {"Berlin", "München", "東京", "مرحبا", "", null};

		int rows = 1000;
		long[] ids = new long[rows];
		String[] cities = new String[rows];
		int[] categories = new int[rows];

		// repeated values to make dictionary encoding effective
		for (int i = 0; i < rows; i++) {
			ids[i] = i;
			cities[i] = values[i % values.length];
			categories[i] = i % 4;
		}

		Array<?>[] columns = {
			ArrayFactory.create(ids),
			ArrayFactory.create(cities),
			ArrayFactory.create(categories)
		};

		FrameBlock original = new FrameBlock(columns, names);

		for (DictEncoding mode : DictEncoding.values()) {
			FrameWriterParquet writer = new FrameWriterParquet(CompressionCodecName.ZSTD, mode);
			writer.writeFrameToHDFS(original, TEMP_FILE, rows, names.length);

			Path path = new Path(TEMP_FILE);

			// verify dictionary usage on the low-cardinality columns
			try(ParquetFileReader reader = ParquetFileReader.open(
				HadoopInputFile.fromPath(path, ConfigurationManager.getCachedJobConf()))) {
				Assert.assertFalse(reader.getFooter().getBlocks().isEmpty());

				for(BlockMetaData block : reader.getFooter().getBlocks()) {
					List<ColumnChunkMetaData> chunks = block.getColumns();
					Assert.assertEquals(names.length, chunks.size());


					for (int c = 1; c < names.length; c++) {
						EncodingStats stats = chunks.get(c).getEncodingStats();
						Assert.assertNotNull(stats);

						boolean expected = mode == DictEncoding.ALL_ON ||
							(mode == DictEncoding.STRING_ONLY && c == 1);

						Assert.assertEquals(mode+ " - " + names[c],
								expected, stats.hasDictionaryEncodedPages());
					}
				}
			}

			// verify decoded values with Spark
			Dataset<Row> result = ParquetTestUtils.sparkSession()
					.read().parquet(TEMP_FILE).orderBy("id");

			Assert.assertArrayEquals(names, result.columns());

			List<Row> actual = result.collectAsList();
			Assert.assertEquals(rows, actual.size());

			for(int r = 0; r < rows; r++)
				for(int c = 0; c < names.length; c++)
					Assert.assertEquals(mode + " - row " + r + ", column " + names[c],
							original.get(r, c), actual.get(r).get(c));
		}
	}

	@Test
	public void testSparkReadsMultipleRowGroups() throws Exception {
		String[] names = {"id", "value", "text"};
		String[] texts = {"Berlin", "Grüße", "東京", "مرحبا", "", null};

		int rows = 4096;
		long rowGroupSize = 16 * 1024L;
		long[] ids = new long[rows];
		Integer[] values = new Integer[rows];
		String[] labels = new String[rows];

		for (int i = 0; i < rows; i++) {
			ids[i] = i;
			if(i % 7 == 0)
				values[i] = null;
			else
				values[i] = i % 11;
			labels[i] = texts[i % texts.length];
		}

		Array<?>[] columns = {
				ArrayFactory.create(ids),
				ArrayFactory.create(values),
				ArrayFactory.create(labels)
		};

		FrameBlock original = new FrameBlock(columns, names);

		// use a small row group size to produce multiple groups in one file
		FrameWriterParquet writer = new FrameWriterParquet(
			CompressionCodecName.UNCOMPRESSED, DictEncoding.ALL_OFF, rowGroupSize);
		writer.writeFrameToHDFS(original, TEMP_FILE, rows, names.length);

		Path path = new Path(TEMP_FILE);

		// verify row group counts and total number of rows
		try(ParquetFileReader reader = ParquetFileReader.open(
			HadoopInputFile.fromPath(path,ConfigurationManager.getCachedJobConf()))) {
			List<BlockMetaData> groups = reader.getFooter().getBlocks();
			Assert.assertTrue("Expected multiple row groups", groups.size() > 1);

			long totalRows = 0;
			for(BlockMetaData group : groups) {
				Assert.assertTrue("Unexpected empty row group", group.getRowCount() > 0);
				totalRows += group.getRowCount();
			}

			Assert.assertEquals(rows, totalRows);
		}

		// verify data integrity across row group boundaries
		Dataset<Row> result = ParquetTestUtils.sparkSession()
				.read().parquet(TEMP_FILE).orderBy("id");

		Assert.assertArrayEquals(names, result.columns());

		List<Row> actual = result.collectAsList();
		Assert.assertEquals(rows, actual.size());

		for (int r = 0; r < rows; r++) {
			for (int c = 0; c < names.length; c++) {
				Assert.assertEquals("Row " + r + ", column " + names[c],
						original.get(r, c), actual.get(r).get(c));
			}
		}
	}

	@Test
	public void testSparkReadsMultiPartFiles() throws Exception {
		FrameBlock original = indexedRandomFrame(60);
		writeTwoParts(original);

		FrameBlock result = sparkReadSorted(TEMP_PAR_PATH, original.getColumnNames());
		TestUtils.compareFrames(original, result, false);
	}

	@Test
	public void testMultiPartFileRoundtrip() throws Exception {
		FrameBlock original = indexedRandomFrame(60);
		writeTwoParts(original);

		FrameBlock result = new FrameReaderParquetParallel().readFrameFromHDFS(TEMP_PAR_PATH, SCHEMA,
			original.getColumnNames(), 60, SCHEMA.length);

		TestUtils.compareFrames(original, result, false);
	}

	@Test
	public void testSequentialReaderMultiPartFileRoundtrip() throws Exception {
		// the serial reader must also expand a directory into its part files, not just the parallel one
		FrameBlock original = indexedRandomFrame(60);
		writeTwoParts(original);

		FrameBlock result = new FrameReaderParquet().readFrameFromHDFS(TEMP_PAR_PATH, SCHEMA, original.getColumnNames(),
			60, SCHEMA.length);

		TestUtils.compareFrames(original, result, false);
	}

	@Test
	public void testParallelWriterPreservesEmptyFrameSchema() throws Exception {
		String[] names = {"id", "text"};
		ValueType[] schema = {ValueType.INT64, ValueType.STRING};

		FrameBlock empty = new FrameBlock(schema, names, 0);

		FrameWriterParquetParallel writer = new FrameWriterParquetParallel();

		// avoid the fallback to the sequential writer for empty frames
		writer.setForcedParallel(true);
		writer.writeFrameToHDFS(empty, TEMP_PAR_PATH, 0, schema.length);

		Dataset<Row> result = ParquetTestUtils.sparkSession()
				.read().parquet(TEMP_PAR_PATH);

		Assert.assertArrayEquals(names, result.columns());
		Assert.assertEquals(DataTypes.LongType,
				result.schema().apply("id").dataType());
		Assert.assertEquals(DataTypes.StringType,
				result.schema().apply("text").dataType());
		Assert.assertEquals(0L, result.count());
	}

	@Test
	public void testForcedParallelWriterRoundTrip() throws Exception {
		FrameBlock original = indexedRandomFrame(20);

		FrameWriterParquetParallel writer = new FrameWriterParquetParallel();
		writer.setForcedParallel(true);
		writer.writeFrameToHDFS(original, TEMP_PAR_PATH, 20, SCHEMA.length);

		FrameBlock result = new FrameReaderParquetParallel().readFrameFromHDFS(TEMP_PAR_PATH, SCHEMA,
			original.getColumnNames(), 20, SCHEMA.length);

		TestUtils.compareFrames(original, result, false);
	}

	@Test
	public void testRoundtripPublicFiles() throws Exception {
		for(String filename : PUBLIC_FILES) {
			ParquetMetadataInfo info = ParquetTestUtils.inferMetadata(filename);

			FrameReaderParquet reader = new FrameReaderParquet();
			FrameBlock original = reader.readFrameFromHDFS(filename, info.schema, info.names, info.rlen, info.clen);

			FrameWriterParquet writer = new FrameWriterParquet();
			writer.writeFrameToHDFS(original, TEMP_FILE, original.getNumRows(), original.getNumColumns());

			FrameBlock result = reader.readFrameFromHDFS(TEMP_FILE, info.schema, info.names, info.rlen, info.clen);

			TestUtils.compareFrames(original, result, false);

			FrameBlock sparkResult = ParquetTestUtils.sparkReadAsFrame(TEMP_FILE, info.schema, info.names);
			TestUtils.compareFrames(original, sparkResult, false);
		}
	}

	/** Random frame over all parquet-supported value types, with the row index in column 0. */
	private static FrameBlock indexedRandomFrame(int rows) {
		FrameBlock fb = TestUtils.generateRandomFrameBlock(rows, SCHEMA, SEED);
		for(int r = 0; r < rows; r++)
			fb.set(r, 0, (long) r);
		return fb;
	}

	private static void writeTwoParts(FrameBlock fb) throws Exception {
		int rows = fb.getNumRows();
		new File(TEMP_PAR_PATH).mkdir();
		FrameWriterParquet writer = new FrameWriterParquet();
		writer.writeFrameToHDFS(fb.slice(0, rows / 2 - 1), TEMP_PAR_PATH + "/part-0.parquet", rows / 2, SCHEMA.length);
		writer.writeFrameToHDFS(fb.slice(rows / 2, rows - 1), TEMP_PAR_PATH + "/part-1.parquet", rows - rows / 2,
			SCHEMA.length);
	}

	/**
	 * Controls the estimated frame size and write parallelism so small
	 * test frames can exercise the parallel writer.
	 */
	private static void writeFrameWithParallelism(FrameBlock frame, int parallelism) throws IOException {
		FrameWriterParquetParallel writer = new FrameWriterParquetParallel();
		long blockSize = InfrastructureAnalyzer.getHDFSBlockSize();

		try (MockedStatic<OptimizerUtils> mocked = Mockito.mockStatic(OptimizerUtils.class, Mockito.CALLS_REAL_METHODS)) {
			mocked.when(() -> OptimizerUtils.estimateSizeExactFrame(
					frame.getNumRows(), frame.getNumColumns()))
					.thenReturn(parallelism * blockSize);

			mocked.when(OptimizerUtils::getParallelBinaryWriteParallelism)
					.thenReturn(parallelism);

			writer.writeFrameToHDFS(frame, TEMP_PAR_PATH, frame.getNumRows(), frame.getNumColumns());
		}
	}

	/**
	 * Checks the schema and row counts of the part files
	 * independently of their names and directory order.
	 */
	private static void verifyPartFiles(List<Type> expectedFields, long... expectedRows)
		throws IOException {
		File[] parts = new File(TEMP_PAR_PATH).listFiles(
		f -> f.isFile() && !f.getName().startsWith(".")
				&& !f.getName().startsWith("_"));
		Assert.assertNotNull(parts);
		Assert.assertEquals(expectedRows.length, parts.length);

		long[] rowCounts = new long[parts.length];

		for (int i = 0; i < parts.length; i++) {
			Path path = new Path(parts[i].getPath());

			try (ParquetFileReader reader = ParquetFileReader.open(
					HadoopInputFile.fromPath(path, ConfigurationManager.getCachedJobConf()))) {
				rowCounts[i] = reader.getRecordCount();
				Assert.assertEquals(parts[i].getName(), expectedFields, reader.getFooter().getFileMetaData().getSchema().getFields());
			}
		}
		long[] sortedExpected = expectedRows.clone();
		Arrays.sort(sortedExpected);
		Arrays.sort(rowCounts);
		Assert.assertArrayEquals(sortedExpected, rowCounts);
	}

	private static FrameBlock sparkReadSorted(String path, String[] names) {
		Dataset<Row> df = ParquetTestUtils.sparkSession().read().parquet(path)
			.select(names[0], Arrays.copyOfRange(names, 1, names.length)).sort(names[0]);
		return ParquetTestUtils.toFrameBlock(df.collectAsList(), SCHEMA, names);
	}
}
